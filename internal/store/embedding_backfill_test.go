package store

import (
	"context"
	"crypto/sha256"
	"database/sql"
	"net/url"
	"os"
	"reflect"
	"slices"
	"testing"
	"time"

	"github.com/linqiu919/better-context-engine/internal/domain"
	"github.com/linqiu919/better-context-engine/internal/identity"
)

// Each PostgreSQL test owns a new database; never migrate or clear the supplied
// database. The URL is opt-in and only supplies a server with CREATE DATABASE.
func backfillPostgres(t *testing.T) *Postgres {
	t.Helper()
	dsn := os.Getenv("BCE_TEST_POSTGRES_URL")
	if dsn == "" {
		t.Skip("BCE_TEST_POSTGRES_URL is not set")
	}
	u, err := url.Parse(dsn)
	if err != nil || (u.Scheme != "postgres" && u.Scheme != "postgresql") {
		t.Fatal("BCE_TEST_POSTGRES_URL must be a PostgreSQL URL")
	}
	admin, err := sql.Open("pgx", dsn)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = admin.Close() })
	name := identity.NewID("bce_backfill")
	if _, err := admin.Exec(`CREATE DATABASE ` + name); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if _, err := admin.Exec(`DROP DATABASE ` + name + ` WITH (FORCE)`); err != nil {
			t.Errorf("drop isolated test database: %v", err)
		}
	})
	u.Path = "/" + name
	db, err := sql.Open("pgx", u.String())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = db.Close() })
	p := &Postgres{db: db, encryptionKey: sha256.Sum256([]byte("backfill-test-encryption-key")), statsPending: map[string]string{}}
	if err := p.migrate(context.Background()); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestEmbeddingBackfillLiveReferences(t *testing.T) {
	for _, backend := range []string{"memory", "postgres"} {
		t.Run(backend, func(t *testing.T) {
			var st Store = NewMemory()
			if backend == "postgres" {
				st = backfillPostgres(t)
			}
			ctx := context.Background()
			must := func(err error) {
				t.Helper()
				if err != nil {
					t.Fatal(err)
				}
			}
			now := time.Now()
			must(st.CreateUser(ctx, domain.User{ID: "owner", Username: "owner", CreatedAt: now, LastActiveAt: now}))
			repo := domain.Repository{ID: "repo", OwnerID: "owner", Name: "repo", SnapshotID: "repo-snapshot", CreatedAt: now, UpdatedAt: now, LastSyncedAt: now}
			must(st.CreateRepository(ctx, repo))
			names := []string{"orphan", "historical", "project", "checkpoint", "repository", "manifest", "embedded", "shared", "legacy-orphan", "legacy-live"}
			for _, name := range names {
				must(st.PutBlob(ctx, domain.Blob{Name: name, Path: name + ".go", Content: "package test", CreatedAt: now}))
				hash := "hash-" + name
				if name == "legacy-orphan" || name == "legacy-live" {
					hash = ""
				}
				must(st.PutChunks(ctx, name, []domain.Chunk{{ID: "chunk-" + name, BlobName: name, ContentHash: hash, StartLine: 1, EndLine: 1}}, nil))
			}
			for _, snap := range []domain.Snapshot{
				{ID: "historical", BlobNames: []string{"historical"}},
				{ID: "project-snapshot", BlobNames: []string{"project", "embedded", "legacy-live"}},
				{ID: "checkpoint-snapshot", BlobNames: []string{"checkpoint"}},
				{ID: "repo-snapshot", RepositoryID: "repo", BlobNames: []string{"repository"}},
				{ID: "shared-snapshot", BlobNames: []string{"shared"}},
			} {
				snap.CreatedAt = now
				must(st.CreateSnapshot(ctx, snap))
			}
			must(st.SaveACEProject(ctx, "owner", domain.ACEProjectRef{Name: "project", SnapshotID: "project-snapshot"}))
			must(st.SaveACEProject(ctx, "owner", domain.ACEProjectRef{Name: "shared-a", SnapshotID: "shared-snapshot"}))
			must(st.SaveACEProject(ctx, "owner", domain.ACEProjectRef{Name: "shared-b", SnapshotID: "shared-snapshot"}))
			must(st.SetUserCheckpoint(ctx, "owner", "checkpoint-snapshot"))
			must(st.ReplaceRepositoryFiles(ctx, "repo", []domain.RepositoryFile{{RepositoryID: "repo", BlobName: "manifest", Path: "manifest.go", UpdatedAt: now}}, nil))
			must(st.PutEmbeddings(ctx, []domain.ChunkEmbedding{{ChunkID: "chunk-embedded", ContentHash: "hash-embedded", ModelID: "model", Dims: 2, Vector: []float32{1, 0}}}))
			want := []string{"checkpoint", "legacy-live", "manifest", "project", "repository", "shared"}
			assertMissing := func(want []string) {
				t.Helper()
				got, err := st.BlobsMissingEmbeddings(ctx, "model", 100)
				must(err)
				slices.Sort(got)
				if !reflect.DeepEqual(got, want) {
					t.Fatalf("missing blobs = %v, want %v", got, want)
				}
			}
			assertMissing(want)
			live, err := st.LiveBlobNames(ctx, append(names, "not-stored"))
			must(err)
			wantLive := map[string]bool{"checkpoint": true, "legacy-live": true, "manifest": true, "project": true, "repository": true, "shared": true, "embedded": true}
			if !reflect.DeepEqual(live, wantLive) {
				t.Fatalf("live blobs = %v, want %v", live, wantLive)
			}
			limited, err := st.BlobsMissingEmbeddings(ctx, "model", 2)
			must(err)
			if len(limited) != 2 {
				t.Fatalf("limited queue = %v, want two live blobs", limited)
			}
			for _, name := range limited {
				if !slices.Contains(want, name) {
					t.Fatalf("limited queue contains ineligible blob %s", name)
				}
			}
			must(st.DeleteACEProject(ctx, "owner", "shared-a", ""))
			assertMissing(want)
			must(st.DeleteACEProject(ctx, "owner", "shared-b", ""))
			assertMissing(want[:len(want)-1])
			if p, ok := st.(*Postgres); ok {
				// Exercise the transitional read path without running a vector migration.
				_, err := p.db.ExecContext(ctx, `CREATE TABLE chunk_embeddings(chunk_id text, model_id text);
					CREATE TABLE hash_embeddings(content_hash text, model_id text);
					INSERT INTO chunk_embeddings VALUES ('chunk-legacy-live','model');
					INSERT INTO hash_embeddings VALUES ('hash-project','model')`)
				must(err)
				p.legacyVec.Store(true)
				assertMissing([]string{"checkpoint", "manifest", "repository"})
			}
		})
	}
}
