package uhaha

import (
	"bytes"
	"encoding/binary"
	"io"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/hashicorp/raft"
	"github.com/tidwall/redlog/v2"
)

// newTestMachine builds a bare machine for unit tests without starting raft.
func newTestMachine(t *testing.T, conf *Config) *machine {
	t.Helper()
	log := redlog.New(io.Discard, nil)
	return machineInit(conf, t.TempDir(), nil, log)
}

// encodeApply packs write commands into a RAW0 raft log payload, avoiding
// snappy so the tests depend only on the machine's own encoder.
func encodeApply(cmds ...[]string) []byte {
	var data []byte
	data = appendUvarint(data, uint64(len(cmds)))
	for _, args := range cmds {
		data = appendUvarint(data, uint64(len(args)))
		for _, arg := range args {
			data = appendUvarint(data, uint64(len(arg)))
			data = append(data, arg...)
		}
	}
	return autoEncode(Raw, data)
}

// applyOne applies a single-entry log and returns its response.
func applyOne(t *testing.T, m *machine, index uint64, data []byte) any {
	t.Helper()
	resps := m.Apply(&raft.Log{Index: index, Term: 1, Data: data}).([]applyResp)
	if len(resps) != 1 {
		t.Fatalf("expected 1 response, got %d", len(resps))
	}
	if resps[0].err != nil {
		t.Fatalf("apply error: %v", resps[0].err)
	}
	return resps[0].resp
}

func hexOf(p []byte) string {
	const hc = "0123456789abcdef"
	out := make([]byte, len(p)*2)
	for i, b := range p {
		out[i*2] = hc[b>>4]
		out[i*2+1] = hc[b&15]
	}
	return string(out)
}

// TestReadContract pins the byte output and seed advance of Read in write
// mode. These values are replicated state: any change breaks log replay
// compatibility with older versions.
func TestReadContract(t *testing.T) {
	cases := []struct {
		n    int
		hex  string // full output
		seed uint64
	}{
		{0, "", 6364136223846793006},
		{1, "16", 13885033948157127959},
		{3, "16659c", 13885033948157127959},
		{4, "16659c37", 13885033948157127959},
		{5, "16659c37bb", 14678909342070756876},
		{10, "16659c37bbb34a5ce023", 14340359694176818205},
		{16, "16659c37bbb34a5ce0231d608c2b381c", 3490389784639564826},
	}
	for _, tc := range cases {
		m := newTestMachine(t, &Config{})
		m.seed = 1
		p := make([]byte, tc.n)
		if n, err := m.Read(p); n != tc.n || err != nil {
			t.Fatalf("len=%d: got n=%d err=%v", tc.n, n, err)
		}
		if got := hexOf(p); got != tc.hex {
			t.Fatalf("len=%d: bytes %s != %s", tc.n, got, tc.hex)
		}
		if uint64(m.seed) != tc.seed {
			t.Fatalf("len=%d: seed %d != %d", tc.n, m.seed, tc.seed)
		}
	}

	// Large read: full length returned, one seed advance per word.
	m := newTestMachine(t, &Config{})
	m.seed = 1
	p := make([]byte, 4096)
	if n, err := m.Read(p); n != 4096 || err != nil {
		t.Fatalf("len=4096: got n=%d err=%v", n, err)
	}
	if got := hexOf(p[:16]); got != "16659c37bbb34a5ce0231d608c2b381c" {
		t.Fatalf("len=4096: prefix %s", got)
	}
	if uint64(m.seed) != 13998345914760760110 {
		t.Fatalf("len=4096: seed %d", m.seed)
	}

	// The first 4-byte block equals the little-endian bytes of Uint32 under
	// the same starting seed.
	m2 := newTestMachine(t, &Config{})
	m2.seed = 1
	u := m2.Uint32()
	m3 := newTestMachine(t, &Config{})
	m3.seed = 1
	var b4 [4]byte
	m3.Read(b4[:])
	if binary.LittleEndian.Uint32(b4[:]) != u {
		t.Fatalf("Read(4) %x != Uint32 %x", b4, u)
	}
}

// TestReadFull pins that io.ReadFull completes a 16-byte fill in one Read
// call, which it could not do while Read returned 0 for a 16-byte buffer.
func TestReadFull(t *testing.T) {
	m := newTestMachine(t, &Config{})
	m.seed = 1
	var buf [16]byte
	n, err := io.ReadFull(m.Rand(), buf[:])
	if n != 16 || err != nil {
		t.Fatalf("io.ReadFull: n=%d err=%v", n, err)
	}
	if got := hexOf(buf[:]); got != "16659c37bbb34a5ce0231d608c2b381c" {
		t.Fatalf("io.ReadFull bytes %s", got)
	}
	if uint64(m.seed) != 3490389784639564826 {
		t.Fatalf("seed %d", m.seed)
	}
}

// TestScalarValues pins Uint32/Uint64/Int/Float64 outputs and seed advance.
func TestScalarValues(t *testing.T) {
	m := newTestMachine(t, &Config{})
	m.seed = 1
	if got := m.Uint32(); got != 932996374 {
		t.Fatalf("Uint32 %d", got)
	}
	if uint64(m.seed) != 13885033948157127959 {
		t.Fatalf("seed after Uint32 %d", m.seed)
	}

	m = newTestMachine(t, &Config{})
	m.seed = 1
	if got := m.Uint64(); got != 4007188915229107168 {
		t.Fatalf("Uint64 %d", got)
	}
	if uint64(m.seed) != 14340359694176818205 {
		t.Fatalf("seed after Uint64 %d", m.seed)
	}

	m = newTestMachine(t, &Config{})
	m.seed = 1
	if got := m.Int(); got != 4007188915229107168 {
		t.Fatalf("Int %d", got)
	}

	m = newTestMachine(t, &Config{})
	m.seed = 1
	if f := m.Float64(); f != 0.21723014628514647 {
		t.Fatalf("Float64 %v", f)
	}
}

// TestUUIDLegacyOutput pins the existing UUID string, which must never change
// because it is recorded by replicated write commands.
func TestUUIDLegacyOutput(t *testing.T) {
	cases := []struct {
		seed int64
		uuid string
	}{
		{1, "65c7b3ac-3d0c-4c6b-1da8-ea1293a2d347"},
		{42, "80c0f6b8-03c7-475f-4eb7-52c8e6ee343f"},
	}
	for _, tc := range cases {
		m := newTestMachine(t, &Config{})
		m.seed = tc.seed
		if got := m.UUID(); got != tc.uuid {
			t.Fatalf("seed=%d: UUID %s != %s", tc.seed, got, tc.uuid)
		}
	}

	// Two successive UUIDs in write mode.
	m := newTestMachine(t, &Config{})
	m.seed = 1
	if got := m.UUID(); got != "65c7b3ac-3d0c-4c6b-1da8-ea1293a2d347" {
		t.Fatalf("first UUID %s", got)
	}
	if got := m.UUID(); got != "ba1cc181-0803-404e-696a-bd0111f42ce2" {
		t.Fatalf("second UUID %s", got)
	}
}

// TestUUIDv4 pins the new variant-correct generator and checks that it
// advances the seed exactly like UUID.
func TestUUIDv4(t *testing.T) {
	cases := []struct {
		seed  int64
		uuid  string
		uuid4 string
	}{
		{1, "65c7b3ac-3d0c-4c6b-1da8-ea1293a2d347",
			"65c7b3ac-3d0c-4c6b-9da8-ea1293a2d347"},
		{42, "80c0f6b8-03c7-475f-4eb7-52c8e6ee343f",
			"80c0f6b8-03c7-475f-8eb7-52c8e6ee343f"},
	}
	for _, tc := range cases {
		m := newTestMachine(t, &Config{})
		m.seed = tc.seed
		legacy := m.UUID()
		legacySeed := m.seed
		if legacy != tc.uuid {
			t.Fatalf("seed=%d: UUID %s != %s", tc.seed, legacy, tc.uuid)
		}

		m = newTestMachine(t, &Config{})
		m.seed = tc.seed
		got := UUIDv4(m)
		if got != tc.uuid4 {
			t.Fatalf("seed=%d: UUIDv4 %s != %s", tc.seed, got, tc.uuid4)
		}
		if m.seed != legacySeed {
			t.Fatalf("seed=%d: UUIDv4 seed %d != UUID seed %d",
				tc.seed, m.seed, legacySeed)
		}
		if v := got[19]; v != '8' && v != '9' && v != 'a' && v != 'b' {
			t.Fatalf("seed=%d: invalid variant %q in %s", tc.seed, v, got)
		}
		// Only position 19 may differ from the legacy output.
		if got[:19] != legacy[:19] || got[20:] != legacy[20:] {
			t.Fatalf("seed=%d: UUIDv4 %s is not a variant-only change of %s",
				tc.seed, got, legacy)
		}
	}

	if got := UUIDv4(nil); got != "" {
		t.Fatalf("UUIDv4(nil) = %q", got)
	}
}

// staticRand is a Rand implementation written outside the machine, used to
// show that the package-level UUIDv4 works with any Rand and that adding a
// method to the Rand interface was not necessary.
type staticRand struct {
	seed int64
	read int
}

func (r *staticRand) next() uint32 {
	r.seed = rincr(r.seed)
	return rgen(r.seed)
}
func (r *staticRand) Int() int {
	return int(uint64(r.next())<<32 | uint64(r.next()))
}
func (r *staticRand) Uint32() uint32 { return r.next() }
func (r *staticRand) Uint64() uint64 {
	return uint64(r.next())<<32 | uint64(r.next())
}
func (r *staticRand) Float64() float64 { return float64(r.next()) / 4294967296.0 }
func (r *staticRand) Read(p []byte) (int, error) {
	r.read++
	for i := 0; i < len(p); i += 4 {
		w := r.next()
		for j := 0; j < 4 && i+j < len(p); j++ {
			p[i+j] = byte(w >> (8 * j))
		}
	}
	return len(p), nil
}
func (r *staticRand) UUID() string {
	b := make([]byte, 36)
	r.Read(b)
	return string(b)
}

var _ Rand = (*staticRand)(nil)

func TestUUIDv4CustomRand(t *testing.T) {
	r := &staticRand{seed: 1}
	got := UUIDv4(r)
	if r.read != 1 {
		t.Fatalf("UUIDv4 made %d Read calls, want 1", r.read)
	}
	if v := got[19]; v != '8' && v != '9' && v != 'a' && v != 'b' {
		t.Fatalf("invalid variant %q in %s", v, got)
	}
}

// TestReadModeNoSeedAdvance pins the read-command semantics: while readers
// are active the seed never moves and repeated calls return the same value.
func TestReadModeNoSeedAdvance(t *testing.T) {
	m := newTestMachine(t, &Config{})
	m.seed = 1
	atomic.AddInt32(&m.readers, 1)
	defer atomic.AddInt32(&m.readers, -1)

	if a, b := m.Uint32(), m.Uint32(); a != b || a != 932996374 {
		t.Fatalf("Uint32 in read mode: %d %d", a, b)
	}
	if a, b := m.Uint64(), m.Uint64(); a != b {
		t.Fatalf("Uint64 in read mode: %d %d", a, b)
	}
	if a, b := m.Int(), m.Int(); a != b {
		t.Fatalf("Int in read mode: %d %d", a, b)
	}
	if a, b := m.Float64(), m.Float64(); a != b {
		t.Fatalf("Float64 in read mode: %v %v", a, b)
	}
	u1, u2 := m.UUID(), m.UUID()
	want := "65c7b3ac-3d0c-4c6b-1da8-ea1293a2d347"
	if u1 != want || u2 != want {
		t.Fatalf("UUID in read mode: %s %s", u1, u2)
	}
	v1, v2 := UUIDv4(m), UUIDv4(m)
	want4 := "65c7b3ac-3d0c-4c6b-9da8-ea1293a2d347"
	if v1 != want4 || v2 != want4 {
		t.Fatalf("UUIDv4 in read mode: %s %s", v1, v2)
	}
	var buf [16]byte
	if n, err := m.Read(buf[:]); n != 16 || err != nil {
		t.Fatalf("Read in read mode: n=%d err=%v", n, err)
	}
	if m.seed != 1 {
		t.Fatalf("seed moved in read mode: %d", m.seed)
	}
}

// TestReadDoesNotDisturbWriteSequence proves that open reads holding the read
// lock do not advance the seed and therefore do not shift the random sequence
// observed by a concurrent write command.
func TestReadDoesNotDisturbWriteSequence(t *testing.T) {
	const numReaders = 2
	entered := make(chan string, numReaders)
	release := make(chan struct{})
	writeEntered := make(chan uint32, 1)

	conf := &Config{}
	conf.AddReadCommand("readuuid", func(um Machine, args []string,
	) (any, error) {
		r := um.Rand()
		val := r.UUID() + "|" + r.UUID()
		entered <- val
		<-release
		return val, nil
	})
	conf.AddWriteCommand("writenum", func(um Machine, args []string,
	) (any, error) {
		v := um.Rand().Uint32()
		writeEntered <- v
		return v, nil
	})
	m := newTestMachine(t, conf)
	m.seed = 1
	m.start = 1 // allow non-tick writes without a prior tick
	atomic.StoreInt32(&m.logLoaded, 1)

	// Each reader mirrors execOpenRead: check logLoaded, take the machine read
	// lock, mark a reader active, and run the command with a reader context.
	s := &service{m: m}
	var wg sync.WaitGroup
	wg.Add(numReaders)
	for i := 0; i < numReaders; i++ {
		go func() {
			defer wg.Done()
			m.mu.RLock()
			atomic.AddInt32(&m.readers, 1)
			defer func() {
				atomic.AddInt32(&m.readers, -1)
				m.mu.RUnlock()
			}()
			cm := contextMachine{reader: true, m: m}
			if _, err := s.m.commands["readuuid"].fn(cm, nil, nil); err != nil {
				t.Errorf("read command: %v", err)
			}
		}()
	}

	// Both readers must be inside the command with the read lock held.
	want := "65c7b3ac-3d0c-4c6b-1da8-ea1293a2d347|" +
		"65c7b3ac-3d0c-4c6b-1da8-ea1293a2d347"
	for i := 0; i < numReaders; i++ {
		if got := <-entered; got != want {
			t.Fatalf("reader %d UUIDs %q", i, got)
		}
	}

	applyDone := make(chan error, 1)
	logData := encodeApply([]string{"writenum"})
	go func() {
		resps := m.Apply(&raft.Log{Index: 1, Term: 1, Data: logData}).([]applyResp)
		applyDone <- resps[0].err
	}()

	// Apply cannot have reached the write command: both readers still hold the
	// read lock, which is exclusive with the apply lock.
	select {
	case v := <-writeEntered:
		t.Fatalf("write command ran before readers released: %d", v)
	default:
	}

	close(release)
	wg.Wait()
	if err := <-applyDone; err != nil {
		t.Fatalf("apply: %v", err)
	}

	select {
	case v := <-writeEntered:
		if v != 932996374 {
			t.Fatalf("write Uint32 %d, want 932996374", v)
		}
	default:
		t.Fatal("write command never ran")
	}
	if uint64(m.seed) != 13885033948157127959 {
		t.Fatalf("final seed %d", m.seed)
	}
}

// testSnapshot is a trivial application snapshot used by the cross-path test.
type testSnapshot struct{ data []byte }

func (s *testSnapshot) Persist(w io.Writer) error {
	_, err := w.Write(s.data)
	return err
}
func (s *testSnapshot) Done(path string) {}

// bufSink is an in-memory raft.SnapshotSink.
type bufSink struct {
	bytes.Buffer
	id string
}

func (b *bufSink) Close() error  { return nil }
func (b *bufSink) ID() string    { return b.id }
func (b *bufSink) Cancel() error { return nil }

var _ raft.SnapshotSink = (*bufSink)(nil)

// newSnapMachine builds a machine whose single write command reads 10 bytes
// and then takes a UUID, and whose snapshot/restore cover simple app data.
func newSnapMachine(t *testing.T) *machine {
	t.Helper()
	conf := &Config{
		Snapshot: func(data any) (Snapshot, error) {
			return &testSnapshot{data: []byte("appdata")}, nil
		},
		Restore: func(rd io.Reader) (any, error) {
			b, err := io.ReadAll(rd)
			return string(b), err
		},
	}
	conf.AddWriteCommand("readuuid", func(um Machine, args []string,
	) (any, error) {
		var buf [10]byte
		n, err := um.Rand().Read(buf[:])
		if err != nil {
			return nil, err
		}
		return [3]any{string(buf[:]), um.Rand().UUID(), n}, nil
	})
	m := newTestMachine(t, conf)
	m.start = 1
	return m
}

// TestSnapshotRestoreContinuesSequence verifies that a machine restored from a
// snapshot continues the replicated random sequence exactly where the
// snapshotting machine left off.
func TestSnapshotRestoreContinuesSequence(t *testing.T) {
	a := newSnapMachine(t)
	a.seed = 1
	logData := encodeApply([]string{"readuuid"})

	r1 := applyOne(t, a, 1, logData).([3]any)
	r2 := applyOne(t, a, 2, logData).([3]any)

	// Snapshot after the second entry, into an in-memory sink.
	fs, err := a.Snapshot()
	if err != nil {
		t.Fatalf("snapshot: %v", err)
	}
	sink := &bufSink{id: "test-snap"}
	if err := fs.Persist(sink); err != nil {
		t.Fatalf("persist: %v", err)
	}

	// Machine A applies the third entry.
	r3a := applyOne(t, a, 3, logData).([3]any)

	// Machine B restores from the buffer and applies the same third entry.
	b := newSnapMachine(t)
	if err := b.Restore(io.NopCloser(bytes.NewReader(sink.Bytes()))); err != nil {
		t.Fatalf("restore: %v", err)
	}
	r3b := applyOne(t, b, 3, logData).([3]any)

	for i := range r3a {
		if r3a[i] != r3b[i] {
			t.Fatalf("replay mismatch at %d: A=%v B=%v", i, r3a, r3b)
		}
	}
	wantUUIDs := []string{
		"6ba1da87-a129-42d3-79c3-ba1cc1814080",
		"2ce2777c-adb5-4196-6360-15b3a35d008a",
		"89bbd5ec-37eb-453b-26fa-de2d598bc787",
	}
	if r1[1] != wantUUIDs[0] || r2[1] != wantUUIDs[1] || r3a[1] != wantUUIDs[2] {
		t.Fatalf("unexpected UUID chain: %v %v %v", r1[1], r2[1], r3a[1])
	}
	if r1[2] != 10 || r2[2] != 10 || r3a[2] != 10 {
		t.Fatalf("Read returned n: %v %v %v", r1[2], r2[2], r3a[2])
	}
	if b.seed != a.seed {
		t.Fatalf("seed mismatch after replay: A=%d B=%d", a.seed, b.seed)
	}
	if got, _ := b.Data().(string); got != "appdata" {
		t.Fatalf("restored data %v", b.Data())
	}
}

// TestApplyBeforeTickRejected documents that Apply rejects non-tick writes
// while start is zero, which is why the tests above set start explicitly.
func TestApplyBeforeTickRejected(t *testing.T) {
	conf := &Config{}
	conf.AddWriteCommand("noop", func(um Machine, args []string,
	) (any, error) {
		return "ran", nil
	})
	m := newTestMachine(t, conf)
	resps := m.Apply(&raft.Log{Index: 1, Term: 1,
		Data: encodeApply([]string{"noop"})}).([]applyResp)
	if resps[0].err != raft.ErrNotLeader {
		t.Fatalf("expected ErrNotLeader, got %v", resps[0].err)
	}
}
