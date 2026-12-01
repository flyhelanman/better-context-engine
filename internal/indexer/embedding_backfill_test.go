package indexer

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/linqiu919/better-context-engine/internal/domain"
	"github.com/linqiu919/better-context-engine/internal/events"
	"github.com/linqiu919/better-context-engine/internal/store"
)

func backfillModelServer(t *testing.T, before func()) *httptest.Server {
	t.Helper()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Input []string `json:"input"`
		}
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Error(err)
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		before()
		data := make([]map[string]any, len(req.Input))
		for i := range data {
			data[i] = map[string]any{"embedding": []float32{1, 0}, "index": i}
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"data": data})
	}))
	t.Cleanup(server.Close)
	return server
}

func backfillWorkerFixture(t *testing.T, st store.Store, count int, live bool, path string) []string {
	t.Helper()
	ctx := context.Background()
	must := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	must(st.PutBlob(ctx, domain.Blob{Name: "blob", Path: path, Content: "package fixture\n", CreatedAt: time.Now()}))
	chunks := make([]domain.Chunk, count)
	ids := make([]string, count)
	for i := range chunks {
		ids[i] = fmt.Sprintf("chunk-%d", i)
		chunks[i] = domain.Chunk{ID: ids[i], BlobName: "blob", ContentHash: fmt.Sprintf("hash-%d", i), StartLine: 1, EndLine: 1}
	}
	must(st.PutChunks(ctx, "blob", chunks, nil))
	if live {
		must(st.CreateSnapshot(ctx, domain.Snapshot{ID: "snapshot", BlobNames: []string{"blob"}, CreatedAt: time.Now()}))
		must(st.SaveACEProject(ctx, "owner", domain.ACEProjectRef{Name: "project", SnapshotID: "snapshot"}))
	}
	return ids
}

func TestPeriodicBackfillSkipsOrphanChunks(t *testing.T) {
	st := store.NewMemory()
	ids := backfillWorkerFixture(t, st, 1, false, "main.go")
	var calls atomic.Int32
	provider := backfillModelServer(t, func() { calls.Add(1) })
	s := New(st, events.New(), ModelDefaults{EmbeddingURL: provider.URL, EmbeddingModel: "model"})
	s.drainMissingEmbeddings()
	if calls.Load() != 0 {
		t.Fatalf("orphan caused %d paid model calls", calls.Load())
	}
	// A real upload explicitly requests embedding before a checkpoint exists.
	s.EnsureEmbeddingsAsync([]string{"blob"})
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		vectors, err := st.EmbeddingsByChunkIDs(context.Background(), ids, "model")
		if err != nil {
			t.Fatal(err)
		}
		if len(vectors) == 1 {
			return
		}
		time.Sleep(time.Millisecond)
	}
	t.Fatal("fresh upload was not embedded before checkpoint creation")
}

func TestPeriodicBackfillRechecksDeletedQueuedGroups(t *testing.T) {
	st := store.NewMemory()
	ids := backfillWorkerFixture(t, st, (embedCommitConcurrency+2)*embedCommitSize, true, "main.go")
	const startedRequests = embedCommitConcurrency * embedCommitSize / embedBatchSize
	var calls atomic.Int32
	started, release := make(chan struct{}), make(chan struct{})
	var releaseOnce sync.Once
	unblock := func() { releaseOnce.Do(func() { close(release) }) }
	provider := backfillModelServer(t, func() {
		if calls.Add(1) == startedRequests {
			close(started)
		}
		<-release
	})
	t.Cleanup(unblock)
	s := New(st, events.New(), ModelDefaults{EmbeddingURL: provider.URL, EmbeddingModel: "model"})
	done := make(chan struct{})
	go func() { s.drainMissingEmbeddings(); close(done) }()
	select {
	case <-started:
	case <-time.After(10 * time.Second):
		t.Fatal("initial model groups did not start")
	}
	// Leave the physical snapshot/blob retained, but remove its last live root.
	if err := st.DeleteACEProject(context.Background(), "owner", "project", ""); err != nil {
		t.Fatal(err)
	}
	unblock()
	select {
	case <-done:
	case <-time.After(10 * time.Second):
		t.Fatal("backfill did not stop after deletion")
	}
	if calls.Load() != startedRequests {
		t.Errorf("model requests = %d, want only %d already in flight", calls.Load(), startedRequests)
	}
	vectors, err := st.EmbeddingsByChunkIDs(context.Background(), ids, "model")
	if err != nil {
		t.Fatal(err)
	}
	if len(vectors) != 0 {
		t.Errorf("deleted data regained %d vectors from stale requests", len(vectors))
	}
}

type unavailableLiveStore struct{ store.Store }

func (s unavailableLiveStore) LiveBlobNames(context.Context, []string) (map[string]bool, error) {
	return nil, errors.New("live reference lookup unavailable")
}

func TestPeriodicBackfillFailsClosedOnLiveLookup(t *testing.T) {
	st := unavailableLiveStore{store.NewMemory()}
	backfillWorkerFixture(t, st, 1, true, "main.go")
	var calls atomic.Int32
	provider := backfillModelServer(t, func() { calls.Add(1) })
	s := New(st, events.New(), ModelDefaults{EmbeddingURL: provider.URL, EmbeddingModel: "model"})
	s.drainMissingEmbeddings()
	if calls.Load() != 0 {
		t.Fatalf("failed eligibility lookup caused %d paid model calls", calls.Load())
	}
}

func TestPeriodicBackfillPreservesSharedHashAfterRepresentativeDeletion(t *testing.T) {
	ctx := context.Background()
	st := store.NewMemory()
	backfillWorkerFixture(t, st, 1, true, "main.go")
	for _, err := range []error{
		st.PutBlob(ctx, domain.Blob{Name: "shared", Path: "main.go", Content: "package fixture\n", CreatedAt: time.Now()}),
		st.PutChunks(ctx, "shared", []domain.Chunk{{ID: "shared-chunk", BlobName: "shared", ContentHash: "hash-0", StartLine: 1, EndLine: 1}}, nil),
		st.CreateSnapshot(ctx, domain.Snapshot{ID: "shared-snapshot", BlobNames: []string{"shared"}, CreatedAt: time.Now()}),
		st.SaveACEProject(ctx, "owner", domain.ACEProjectRef{Name: "other", SnapshotID: "shared-snapshot"}),
	} {
		if err != nil {
			t.Fatal(err)
		}
	}
	var calls atomic.Int32
	provider := backfillModelServer(t, func() {
		calls.Add(1)
		if err := st.DeleteACEProject(ctx, "owner", "project", ""); err != nil {
			t.Error(err)
		}
	})
	s := New(st, events.New(), ModelDefaults{EmbeddingURL: provider.URL, EmbeddingModel: "model"})
	// Fix the representative order; both chunks have the same content hash.
	n, err := s.embedMissing(ctx, s.embeddingConfig(ctx), []string{"blob", "shared"}, true)
	if err != nil || n != 1 {
		t.Fatalf("shared hash commit = %d, %v; want one vector for the live reference", n, err)
	}
	s.drainMissingEmbeddings()
	if calls.Load() != 1 {
		t.Fatalf("shared hash was paid for %d times", calls.Load())
	}
	vectors, err := st.EmbeddingsByChunkIDs(ctx, []string{"shared-chunk"}, "model")
	if err != nil || len(vectors["shared-chunk"]) != 2 {
		t.Fatalf("live shared chunk lost its vector: %v, %v", vectors, err)
	}
}

func TestPeriodicBackfillRechecksQueuedSummaries(t *testing.T) {
	ctx := context.Background()
	st := store.NewMemory()
	backfillWorkerFixture(t, st, (summarizeConcurrency+2)*summarizeBatch, true, "custom.properties")
	var calls atomic.Int32
	started, release := make(chan struct{}), make(chan struct{})
	var releaseOnce sync.Once
	unblock := func() { releaseOnce.Do(func() { close(release) }) }
	provider := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/chat/completions" {
			t.Errorf("unexpected model call %s", r.URL.Path)
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		if calls.Add(1) == summarizeConcurrency {
			close(started)
		}
		<-release
		var content strings.Builder
		for i := 1; i <= summarizeBatch; i++ {
			fmt.Fprintf(&content, "%d: custom application setting\n", i)
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"choices": []any{map[string]any{"message": map[string]string{"content": content.String()}}}})
	}))
	t.Cleanup(provider.Close)
	t.Cleanup(unblock)
	s := New(st, events.New(), ModelDefaults{EmbeddingURL: provider.URL, EmbeddingModel: "model", EnhancerURL: provider.URL, EnhancerModel: "summary"})
	done := make(chan struct{})
	go func() { s.drainMissingEmbeddings(); close(done) }()
	select {
	case <-started:
	case <-time.After(10 * time.Second):
		t.Fatal("summary groups did not start")
	}
	if err := st.DeleteACEProject(ctx, "owner", "project", ""); err != nil {
		t.Fatal(err)
	}
	unblock()
	select {
	case <-done:
	case <-time.After(10 * time.Second):
		t.Fatal("backfill did not finish after deletion")
	}
	if calls.Load() != summarizeConcurrency {
		t.Errorf("summary calls = %d, want only %d already in flight", calls.Load(), summarizeConcurrency)
	}
	chunks, err := st.ChunksByBlobNames(ctx, []string{"blob"})
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range chunks {
		if c.Summary != "" {
			t.Fatal("deleted data regained a summary from a stale response")
		}
	}
}
