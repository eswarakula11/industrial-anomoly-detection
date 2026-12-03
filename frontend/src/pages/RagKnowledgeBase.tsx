/**
 * RAG Knowledge Base — Phase 11
 *
 * Tabs:
 *   1. Knowledge Base  — document list, index status, upload
 *   2. Retrieval Test  — query interface to test semantic search
 *   3. Document Viewer — chunk previews and metadata
 */

import { useState, useEffect, useRef } from "react";
import {
  BookOpen, Upload, Loader2, Trash2, RefreshCw, Search,
  FileText, Info, AlertTriangle, ChevronDown, ChevronRight,
  CheckCircle2, XCircle,
} from "lucide-react";
import { PageHeader } from "@/components/ui/PageHeader";
import { Card } from "@/components/ui/Card";
import { Button } from "@/components/ui/Button";
import { EmptyState } from "@/components/empty-state/EmptyState";
import {
  getRagStatus, listRagDocuments, getRagDocument,
  deleteRagDocument, reindexDocument, ragRetrieve, listRagChunks,
} from "@/services/api";
import type { RagDocument, RagIndexStatus, RetrievedSource } from "@/types";

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

const TABS = [
  { id: "kb", label: "Knowledge Base", icon: BookOpen },
  { id: "retrieve", label: "Retrieval Test", icon: Search },
  { id: "viewer", label: "Document Viewer", icon: FileText },
];

const SCORE_DISCLAIMER =
  "Similarity score = 1/(1+L2_distance) — NOT a probability of factual correctness.";

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function StatusPill({ status }: { status: string }) {
  if (status === "indexed") return <span className="text-xs bg-green-900/50 text-green-300 px-2 py-0.5 rounded">indexed</span>;
  if (status === "processing") return <span className="text-xs bg-blue-900/50 text-blue-300 px-2 py-0.5 rounded">processing</span>;
  if (status === "failed") return <span className="text-xs bg-red-900/50 text-red-300 px-2 py-0.5 rounded">failed</span>;
  return <span className="text-xs bg-slate-700 text-slate-400 px-2 py-0.5 rounded">{status}</span>;
}

function ScoreBar({ score }: { score: number }) {
  const pct = Math.round(score * 100);
  return (
    <div className="flex items-center gap-2">
      <div className="w-16 bg-slate-800 rounded-full h-1.5">
        <div
          className="bg-blue-500 h-1.5 rounded-full"
          style={{ width: `${Math.min(pct, 100)}%` }}
        />
      </div>
      <span className="text-xs text-slate-400 font-mono">{score.toFixed(3)}</span>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Tab: Knowledge Base
// ---------------------------------------------------------------------------

function KnowledgeBaseTab() {
  const [docs, setDocs] = useState<RagDocument[]>([]);
  const [status, setStatus] = useState<RagIndexStatus | null>(null);
  const [loading, setLoading] = useState(true);
  const [uploading, setUploading] = useState(false);
  const [reindexing, setReindexing] = useState<string | null>(null);
  const [deleting, setDeleting] = useState<string | null>(null);
  const [error, setError] = useState("");
  const fileInputRef = useRef<HTMLInputElement>(null);

  const load = async () => {
    setLoading(true);
    try {
      const [docsRes, statusRes] = await Promise.all([listRagDocuments(), getRagStatus()]);
      if (docsRes.status === "ok" && docsRes.data) setDocs(docsRes.data);
      if (statusRes.status === "ok" && statusRes.data) setStatus(statusRes.data);
    } catch { /* ignore */ }
    setLoading(false);
  };

  useEffect(() => { load(); }, []);

  const handleUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = e.target.files;
    if (!files || files.length === 0) return;
    setUploading(true);
    setError("");
    const formData = new FormData();
    Array.from(files).forEach((f) => formData.append("files", f));
    try {
      const resp = await fetch("/api/rag/ingest", { method: "POST", body: formData });
      const data = await resp.json();
      if (data.status === "ok") {
        await load();
      } else {
        setError(data.error?.message || "Upload failed");
      }
    } catch (e: unknown) {
      setError("Upload failed");
    } finally {
      setUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  };

  const handleReindex = async (docId: string) => {
    setReindexing(docId);
    try {
      await reindexDocument(docId);
      await load();
    } catch { /* ignore */ }
    setReindexing(null);
  };

  const handleDelete = async (docId: string) => {
    setDeleting(docId);
    try {
      await deleteRagDocument(docId);
      setDocs((prev) => prev.filter((d) => d.id !== docId));
    } catch { /* ignore */ }
    setDeleting(null);
  };

  return (
    <div className="space-y-5">
      {/* Index status cards */}
      {status && (
        <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
          {[
            ["Documents", status.n_documents],
            ["Chunks", status.n_chunks],
            ["Indexed", status.n_indexed_chunks],
            ["FAISS Size", status.faiss_index_size],
          ].map(([label, val]) => (
            <Card key={String(label)}>
              <p className="text-xs text-slate-500 mb-1">{label}</p>
              <p className="text-2xl font-bold text-slate-200">{val}</p>
            </Card>
          ))}
        </div>
      )}

      {/* Upload */}
      <Card>
        <div className="flex items-center justify-between flex-wrap gap-3">
          <div>
            <h3 className="text-sm font-semibold text-slate-300">Upload Documents</h3>
            <p className="text-xs text-slate-500 mt-0.5">
              Supported: PDF, DOCX, TXT — Embedding model: {status?.embedding_model || "all-MiniLM-L6-v2"}
            </p>
          </div>
          <div className="flex gap-2">
            <input
              ref={fileInputRef}
              type="file"
              accept=".pdf,.docx,.txt,.csv,.xlsx"
              multiple
              className="hidden"
              onChange={handleUpload}
            />
            <Button onClick={() => fileInputRef.current?.click()} disabled={uploading}>
              {uploading
                ? <><Loader2 className="w-4 h-4 inline mr-1 animate-spin" /> Ingesting...</>
                : <><Upload className="w-4 h-4 inline mr-1" /> Upload Documents</>
              }
            </Button>
            <Button variant="secondary" onClick={load}>
              <RefreshCw className="w-4 h-4" />
            </Button>
          </div>
        </div>
      </Card>

      {error && <Card className="border-red-800"><p className="text-sm text-red-400">{error}</p></Card>}

      {/* Embedding model status */}
      {status && (
        <div className={`flex items-center gap-2 px-3 py-2 rounded-lg text-xs ${status.embedding_model_loaded ? "bg-green-950/40 border border-green-800/40 text-green-300" : "bg-amber-950/40 border border-amber-800/40 text-amber-300"}`}>
          {status.embedding_model_loaded
            ? <CheckCircle2 className="w-4 h-4 shrink-0" />
            : <AlertTriangle className="w-4 h-4 shrink-0" />
          }
          <span>
            {status.embedding_model_loaded
              ? `Embedding model loaded: ${status.embedding_model}`
              : "Embedding model not loaded. Install sentence-transformers for semantic search."
            }
          </span>
        </div>
      )}

      {/* Document list */}
      {loading ? (
        <div className="flex justify-center py-12"><Loader2 className="w-8 h-8 animate-spin text-slate-500" /></div>
      ) : docs.length === 0 ? (
        <EmptyState
          icon={<BookOpen className="w-12 h-12" />}
          title="No Documents Ingested"
          message="Upload technical documents (PDF, DOCX, TXT) using the button above. Equipment manuals, maintenance guides, and fault-code references are ideal."
        />
      ) : (
        <div className="space-y-2">
          {docs.map((doc) => (
            <Card key={doc.id}>
              <div className="flex items-start justify-between gap-3">
                <div className="flex-1 min-w-0">
                  <div className="flex items-center gap-2 flex-wrap mb-1">
                    <span className="text-sm font-medium text-slate-200 truncate">{doc.title}</span>
                    <StatusPill status={doc.status} />
                    <span className="text-xs text-slate-500 uppercase">{doc.file_type}</span>
                  </div>
                  <div className="flex flex-wrap gap-3 text-xs text-slate-500">
                    <span>{doc.n_chunks} chunks</span>
                    {doc.n_tokens && <span>{doc.n_tokens.toLocaleString()} tokens</span>}
                    {doc.ingested_at && <span>{doc.ingested_at.slice(0, 10)}</span>}
                    {doc.embedding_model && <span>emb: {doc.embedding_model.split("/").pop()}</span>}
                  </div>
                </div>
                <div className="flex gap-1 shrink-0">
                  <button
                    onClick={() => handleReindex(doc.id)}
                    disabled={reindexing === doc.id}
                    className="p-1.5 text-slate-500 hover:text-slate-200 transition-colors"
                    title="Re-index"
                  >
                    {reindexing === doc.id
                      ? <Loader2 className="w-4 h-4 animate-spin" />
                      : <RefreshCw className="w-4 h-4" />
                    }
                  </button>
                  <button
                    onClick={() => handleDelete(doc.id)}
                    disabled={deleting === doc.id}
                    className="p-1.5 text-slate-500 hover:text-red-400 transition-colors"
                    title="Delete (index only — source file preserved)"
                  >
                    {deleting === doc.id
                      ? <Loader2 className="w-4 h-4 animate-spin" />
                      : <Trash2 className="w-4 h-4" />
                    }
                  </button>
                </div>
              </div>
            </Card>
          ))}
        </div>
      )}

      <div className="flex items-start gap-2 text-xs text-slate-600 mt-2">
        <Info className="w-3 h-3 mt-0.5 shrink-0" />
        <span>Deleting a document removes its index entries. Original source files are preserved on disk.</span>
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Tab: Retrieval Test
// ---------------------------------------------------------------------------

function RetrievalTestTab() {
  const [query, setQuery] = useState("");
  const [topK, setTopK] = useState(5);
  const [loading, setLoading] = useState(false);
  const [results, setResults] = useState<RetrievedSource[]>([]);
  const [searched, setSearched] = useState(false);
  const [expanded, setExpanded] = useState<number | null>(null);

  const handleSearch = async () => {
    if (!query.trim()) return;
    setLoading(true);
    setResults([]);
    setSearched(false);
    try {
      const res = await ragRetrieve({ query: query.trim(), top_k: topK });
      if (res.status === "ok" && res.data) {
        setResults(res.data.results);
      }
    } catch { /* ignore */ }
    setSearched(true);
    setLoading(false);
  };

  return (
    <div className="space-y-5">
      <Card>
        <h3 className="text-sm font-semibold text-slate-300 mb-3">Semantic Retrieval Test</h3>
        <div className="flex gap-3 items-end">
          <div className="flex-1">
            <label className="text-xs text-slate-400 block mb-1">Query</label>
            <input
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && handleSearch()}
              placeholder="e.g. bearing failure vibration symptoms maintenance procedure"
              className="w-full bg-slate-800 border border-slate-700 rounded-lg px-3 py-2 text-sm text-slate-200 focus:outline-none focus:border-blue-600"
            />
          </div>
          <div className="w-20">
            <label className="text-xs text-slate-400 block mb-1">Top-K</label>
            <input
              type="number" min={1} max={20} value={topK}
              onChange={(e) => setTopK(parseInt(e.target.value) || 5)}
              className="w-full bg-slate-800 border border-slate-700 rounded-lg px-3 py-2 text-sm text-slate-200"
            />
          </div>
          <Button onClick={handleSearch} disabled={loading || !query.trim()}>
            {loading ? <Loader2 className="w-4 h-4 animate-spin" /> : <Search className="w-4 h-4" />}
          </Button>
        </div>
      </Card>

      {searched && results.length === 0 && !loading && (
        <EmptyState
          icon={<Search className="w-12 h-12" />}
          title="No Results"
          message="No matching passages found. Upload documents first, or try a different query."
        />
      )}

      {results.length > 0 && (
        <div className="space-y-3">
          <div className="flex items-center gap-2">
            <p className="text-xs text-slate-500">{results.length} results</p>
            <span className="text-xs text-slate-600 italic">{SCORE_DISCLAIMER}</span>
          </div>
          {results.map((r, i) => (
            <Card key={i}>
              <div
                className="flex items-start justify-between cursor-pointer"
                onClick={() => setExpanded(expanded === i ? null : i)}
              >
                <div className="flex-1 min-w-0">
                  <div className="flex items-center gap-2 flex-wrap mb-1">
                    <span className="text-sm font-medium text-slate-200">{r.document_title}</span>
                    {r.page != null && <span className="text-xs text-slate-500">p.{r.page}</span>}
                    {r.section && <span className="text-xs text-slate-500">{r.section}</span>}
                  </div>
                  <ScoreBar score={r.relevance_score} />
                  <p className="text-xs text-slate-400 mt-1 line-clamp-2">{r.text}</p>
                </div>
                {expanded === i ? <ChevronDown className="w-4 h-4 text-slate-500 ml-2 shrink-0" /> : <ChevronRight className="w-4 h-4 text-slate-500 ml-2 shrink-0" />}
              </div>
              {expanded === i && (
                <div className="mt-3 pt-3 border-t border-slate-800">
                  <p className="text-sm text-slate-300 font-mono whitespace-pre-wrap leading-relaxed">{r.text}</p>
                  <p className="text-xs text-slate-600 mt-2">Source: {r.source_file}</p>
                </div>
              )}
            </Card>
          ))}
        </div>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Tab: Document Viewer
// ---------------------------------------------------------------------------

function DocumentViewerTab() {
  const [docs, setDocs] = useState<RagDocument[]>([]);
  const [selectedDocId, setSelectedDocId] = useState("");
  const [detail, setDetail] = useState<(RagDocument & { chunk_previews: { chunk_index: number; text: string; page: number | null; section: string | null }[] }) | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    listRagDocuments().then((res) => {
      if (res.status === "ok" && res.data) setDocs(res.data);
    });
  }, []);

  const handleSelectDoc = async (id: string) => {
    setSelectedDocId(id);
    if (!id) { setDetail(null); return; }
    setLoading(true);
    try {
      const res = await getRagDocument(id);
      if (res.status === "ok" && res.data) setDetail(res.data as unknown as typeof detail);
    } catch { /* ignore */ }
    setLoading(false);
  };

  return (
    <div className="space-y-4">
      <Card>
        <label className="text-xs text-slate-400 block mb-1">Select Document</label>
        <select
          value={selectedDocId}
          onChange={(e) => handleSelectDoc(e.target.value)}
          className="w-full bg-slate-800 border border-slate-700 rounded-lg px-3 py-2 text-sm text-slate-200"
        >
          <option value="">— select a document —</option>
          {docs.map((d) => (
            <option key={d.id} value={d.id}>{d.title} ({d.file_type})</option>
          ))}
        </select>
      </Card>

      {loading && <div className="flex justify-center py-8"><Loader2 className="w-6 h-6 animate-spin text-slate-500" /></div>}

      {detail && !loading && (
        <div className="space-y-3">
          <Card>
            <h3 className="text-sm font-semibold text-slate-300 mb-2">{detail.title}</h3>
            <div className="grid grid-cols-2 md:grid-cols-4 gap-3 text-xs">
              {[
                ["File", detail.source_file],
                ["Type", detail.file_type?.toUpperCase()],
                ["Chunks", String(detail.n_chunks)],
                ["Tokens", String(detail.n_tokens ?? "—")],
                ["Status", detail.status],
                ["Embedding", detail.embedding_model?.split("/").pop() ?? "—"],
              ].map(([label, val]) => (
                <div key={label}>
                  <p className="text-slate-500">{label}</p>
                  <p className="text-slate-200 font-medium truncate">{val}</p>
                </div>
              ))}
            </div>
          </Card>

          {detail.chunk_previews?.length > 0 && (
            <div>
              <p className="text-xs text-slate-500 mb-2">First {detail.chunk_previews.length} chunk(s):</p>
              {detail.chunk_previews.map((c) => (
                <Card key={c.chunk_index} className="mb-2">
                  <div className="flex items-center gap-2 mb-1">
                    <span className="text-xs text-slate-500">Chunk #{c.chunk_index}</span>
                    {c.page != null && <span className="text-xs text-slate-500">p.{c.page}</span>}
                    {c.section && <span className="text-xs text-slate-500">{c.section}</span>}
                  </div>
                  <p className="text-xs text-slate-300 font-mono">{c.text}</p>
                </Card>
              ))}
            </div>
          )}
        </div>
      )}

      {!selectedDocId && !loading && (
        <EmptyState
          icon={<FileText className="w-12 h-12" />}
          title="Select a Document"
          message="Choose a document from the dropdown to view its metadata and chunk previews."
        />
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Main page
// ---------------------------------------------------------------------------

export default function RagKnowledgeBase() {
  const [activeTab, setActiveTab] = useState("kb");

  return (
    <div>
      <PageHeader
        title="RAG Knowledge Base"
        description="Upload technical documents for semantic retrieval. Every retrieved passage includes source citations."
      />

      <div className="flex gap-1 mb-6 border-b border-slate-800">
        {TABS.map((tab) => {
          const Icon = tab.icon;
          return (
            <button
              key={tab.id}
              onClick={() => setActiveTab(tab.id)}
              className={`flex items-center gap-2 px-4 py-2.5 text-sm font-medium border-b-2 transition-colors -mb-px ${
                activeTab === tab.id
                  ? "border-blue-500 text-blue-400"
                  : "border-transparent text-slate-500 hover:text-slate-300"
              }`}
            >
              <Icon className="w-4 h-4" />
              {tab.label}
            </button>
          );
        })}
      </div>

      {activeTab === "kb" && <KnowledgeBaseTab />}
      {activeTab === "retrieve" && <RetrievalTestTab />}
      {activeTab === "viewer" && <DocumentViewerTab />}
    </div>
  );
}
