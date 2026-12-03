/**
 * LLM Assistant — Phase 11
 *
 * Tabs:
 *   1. Chat             — conversational RAG-grounded Q&A
 *   2. Investigation    — root-cause investigation for a selected candidate
 *   3. LLM Status       — provider configuration status
 *
 * Scientific disclaimers:
 *   - LLM never claims to detect anomalies
 *   - LLM never confirms physical root causes
 *   - All answers are grounded in retrieved documents + project evidence
 *   - Insufficient evidence is explicitly stated
 */

import { useState, useEffect, useRef } from "react";
import {
  MessageSquare, Send, Loader2, Trash2, Plus, Info,
  AlertTriangle, FileText, GitBranch, Settings, CheckCircle2,
  XCircle, ChevronDown, ChevronRight,
} from "lucide-react";
import { PageHeader } from "@/components/ui/PageHeader";
import { Card } from "@/components/ui/Card";
import { Button } from "@/components/ui/Button";
import { EmptyState } from "@/components/empty-state/EmptyState";
import {
  getLlmStatus, sendChatMessage, listConversations, getConversation,
  deleteConversationApi, investigateRootCause,
} from "@/services/api";
import type {
  LlmStatus, Conversation, ChatMessage, Citation,
  InvestigationRun, RetrievedSource,
} from "@/types";

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

const TABS = [
  { id: "chat", label: "Chat", icon: MessageSquare },
  { id: "investigate", label: "Investigation", icon: GitBranch },
  { id: "status", label: "LLM Status", icon: Settings },
];

const DISCLAIMER =
  "LLM answers are grounded in retrieved documents and project evidence. " +
  "The LLM does not detect anomalies or confirm physical root causes. " +
  "All suggestions require engineering verification.";

// ---------------------------------------------------------------------------
// Citation panel
// ---------------------------------------------------------------------------

function CitationList({ citations }: { citations: Citation[] }) {
  const [open, setOpen] = useState(false);
  if (!citations || citations.length === 0) return null;
  return (
    <div className="mt-2">
      <button
        onClick={() => setOpen((v) => !v)}
        className="flex items-center gap-1 text-xs text-slate-500 hover:text-slate-300"
      >
        {open ? <ChevronDown className="w-3 h-3" /> : <ChevronRight className="w-3 h-3" />}
        {citations.length} source{citations.length > 1 ? "s" : ""}
      </button>
      {open && (
        <div className="mt-1 space-y-1">
          {citations.map((c, i) => (
            <div key={i} className="text-xs bg-slate-800/60 rounded px-2 py-1">
              <span className="text-blue-400 font-medium">{c.document_title}</span>
              {c.page != null && <span className="text-slate-500 ml-1">p.{c.page}</span>}
              {c.section && <span className="text-slate-500 ml-1">· {c.section}</span>}
              <p className="text-slate-500 mt-0.5 line-clamp-1">{c.text_preview}</p>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Message bubble
// ---------------------------------------------------------------------------

function MessageBubble({ msg }: { msg: ChatMessage }) {
  const isUser = msg.role === "user";
  return (
    <div className={`flex ${isUser ? "justify-end" : "justify-start"} mb-3`}>
      <div
        className={`max-w-[85%] rounded-2xl px-4 py-3 text-sm ${
          isUser
            ? "bg-blue-700/70 text-white rounded-br-sm"
            : "bg-slate-800 text-slate-200 rounded-bl-sm"
        }`}
      >
        <p className="whitespace-pre-wrap leading-relaxed">{msg.content}</p>
        {!isUser && msg.citations && msg.citations.length > 0 && (
          <CitationList citations={msg.citations} />
        )}
        {!isUser && msg.llm_model && (
          <p className="text-xs text-slate-600 mt-1">via {msg.llm_model}</p>
        )}
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Tab: Chat
// ---------------------------------------------------------------------------

function ChatTab() {
  const [question, setQuestion] = useState("");
  const [analysisId, setAnalysisId] = useState("");
  const [topK, setTopK] = useState(5);
  const [sending, setSending] = useState(false);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [sources, setSources] = useState<RetrievedSource[]>([]);
  const [showSources, setShowSources] = useState(false);
  const [error, setError] = useState("");
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    listConversations().then((res) => {
      if (res.status === "ok" && Array.isArray(res.data)) setConversations(res.data);
    });
  }, []);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const handleSend = async () => {
    const q = question.trim();
    if (!q || sending) return;
    setQuestion("");
    setSending(true);
    setError("");

    // Optimistically add user message
    const userMsg: ChatMessage = {
      id: "tmp-user",
      role: "user",
      content: q,
      citations: [],
      llm_model: null,
      created_at: new Date().toISOString(),
    };
    setMessages((prev) => [...prev, userMsg]);

    try {
      const res = await sendChatMessage({
        question: q,
        conversation_id: conversationId ?? undefined,
        analysis_id: analysisId || undefined,
        top_k_retrieve: topK,
      });

      if (res.status === "ok" && res.data) {
        const data = res.data;
        setConversationId(data.conversation_id);
        setSources(data.retrieved_sources || []);

        const assistantMsg: ChatMessage = {
          id: data.message_id,
          role: "assistant",
          content: data.answer,
          citations: data.citations || [],
          llm_model: null,
          created_at: new Date().toISOString(),
        };
        setMessages((prev) => [...prev.slice(0, -1), userMsg, assistantMsg]);

        // Update conversation list
        listConversations().then((r) => {
          if (r.status === "ok" && Array.isArray(r.data)) setConversations(r.data);
        });
      } else {
        setError("Request failed");
        setMessages((prev) => prev.slice(0, -1));
      }
    } catch (e: unknown) {
      const err = e as { error?: { message?: string } };
      setError(err?.error?.message || "Chat failed");
      setMessages((prev) => prev.slice(0, -1));
    } finally {
      setSending(false);
    }
  };

  const handleNewConversation = () => {
    setConversationId(null);
    setMessages([]);
    setSources([]);
    setError("");
  };

  const handleLoadConversation = async (id: string) => {
    try {
      const res = await getConversation(id);
      if (res.status === "ok" && res.data?.messages) {
        setConversationId(id);
        setMessages(res.data.messages);
      }
    } catch { /* ignore */ }
  };

  const handleDeleteConversation = async (id: string, e: React.MouseEvent) => {
    e.stopPropagation();
    await deleteConversationApi(id);
    setConversations((prev) => prev.filter((c) => c.id !== id));
    if (conversationId === id) handleNewConversation();
  };

  return (
    <div className="flex gap-4 h-[70vh]">
      {/* Conversation list sidebar */}
      <div className="w-56 shrink-0 flex flex-col gap-2">
        <Button onClick={handleNewConversation} variant="secondary" className="w-full text-xs">
          <Plus className="w-3 h-3 mr-1" /> New Chat
        </Button>
        <div className="flex-1 overflow-y-auto space-y-1">
          {conversations.map((c) => (
            <button
              key={c.id}
              onClick={() => handleLoadConversation(c.id)}
              className={`w-full text-left text-xs px-2 py-1.5 rounded flex items-center justify-between gap-1 transition-colors ${
                conversationId === c.id
                  ? "bg-blue-900/50 text-blue-200"
                  : "text-slate-400 hover:bg-slate-800"
              }`}
            >
              <span className="truncate">{c.title || "Conversation"}</span>
              <button
                onClick={(e) => handleDeleteConversation(c.id, e)}
                className="shrink-0 opacity-0 hover:opacity-100 group-hover:opacity-100 text-slate-500 hover:text-red-400"
              >
                <Trash2 className="w-3 h-3" />
              </button>
            </button>
          ))}
        </div>
      </div>

      {/* Chat area */}
      <div className="flex-1 flex flex-col gap-3 min-w-0">
        {/* Config row */}
        <div className="flex gap-2 items-center flex-wrap">
          <input
            value={analysisId}
            onChange={(e) => setAnalysisId(e.target.value)}
            placeholder="Optional: analysis_id for project context"
            className="flex-1 bg-slate-800 border border-slate-700 rounded px-2 py-1 text-xs text-slate-300 focus:outline-none"
          />
          <input
            type="number" min={1} max={10} value={topK}
            onChange={(e) => setTopK(parseInt(e.target.value) || 5)}
            className="w-16 bg-slate-800 border border-slate-700 rounded px-2 py-1 text-xs text-slate-300"
            title="Top-K passages to retrieve"
          />
          {sources.length > 0 && (
            <button
              onClick={() => setShowSources((v) => !v)}
              className="text-xs text-blue-400 hover:text-blue-300"
            >
              {sources.length} source{sources.length > 1 ? "s" : ""}
            </button>
          )}
        </div>

        {/* Sources panel */}
        {showSources && sources.length > 0 && (
          <Card>
            <p className="text-xs text-slate-500 mb-2">Retrieved sources for last query:</p>
            {sources.map((s, i) => (
              <div key={i} className="text-xs border-b border-slate-800 pb-1 mb-1 last:border-0">
                <span className="text-blue-400">{s.document_title}</span>
                {s.page != null && <span className="text-slate-500 ml-1">p.{s.page}</span>}
                <span className="text-slate-500 ml-1 font-mono">{s.relevance_score.toFixed(3)}</span>
                <p className="text-slate-500 line-clamp-1 mt-0.5">{s.text}</p>
              </div>
            ))}
          </Card>
        )}

        {/* Messages */}
        <div className="flex-1 overflow-y-auto bg-slate-900/40 rounded-xl p-3">
          {messages.length === 0 && (
            <div className="flex flex-col items-center justify-center h-full text-center">
              <MessageSquare className="w-10 h-10 text-slate-600 mb-3" />
              <p className="text-sm text-slate-500">Ask a question about your equipment, anomalies, or maintenance procedures.</p>
              <p className="text-xs text-slate-600 mt-1">Answers are grounded in uploaded documents and project evidence.</p>
            </div>
          )}
          {messages.map((msg, i) => <MessageBubble key={i} msg={msg} />)}
          {sending && (
            <div className="flex justify-start mb-3">
              <div className="bg-slate-800 rounded-2xl rounded-bl-sm px-4 py-3">
                <Loader2 className="w-4 h-4 animate-spin text-slate-400" />
              </div>
            </div>
          )}
          <div ref={bottomRef} />
        </div>

        {error && <p className="text-xs text-red-400">{error}</p>}

        {/* Input */}
        <div className="flex gap-2">
          <input
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && !e.shiftKey && handleSend()}
            placeholder="Ask about anomalies, failure modes, maintenance procedures..."
            className="flex-1 bg-slate-800 border border-slate-700 rounded-xl px-4 py-2.5 text-sm text-slate-200 focus:outline-none focus:border-blue-600"
          />
          <Button onClick={handleSend} disabled={!question.trim() || sending}>
            <Send className="w-4 h-4" />
          </Button>
        </div>

        <p className="text-xs text-slate-600 text-center">{DISCLAIMER}</p>
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Tab: Root-Cause Investigation
// ---------------------------------------------------------------------------

function InvestigationTab() {
  const [candidateId, setCandidateId] = useState("");
  const [topK, setTopK] = useState(5);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<InvestigationRun | null>(null);
  const [error, setError] = useState("");

  const handleInvestigate = async () => {
    if (!candidateId.trim()) return;
    setLoading(true);
    setError("");
    setResult(null);
    try {
      const res = await investigateRootCause({
        candidate_id: candidateId.trim(),
        top_k_retrieve: topK,
      });
      if (res.status === "ok" && res.data) setResult(res.data);
      else setError("Investigation failed");
    } catch (e: unknown) {
      const err = e as { error?: { message?: string } };
      setError(err?.error?.message || "Investigation failed");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-5">
      {/* Info banner */}
      <div className="flex items-start gap-2 bg-amber-950/40 border border-amber-800/50 rounded-lg px-3 py-2 text-xs text-amber-300">
        <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
        <span>
          Investigation summaries are LLM-generated from retrieved evidence. They are hypotheses, not confirmed physical diagnoses.
          All findings require engineering verification.
        </span>
      </div>

      <Card>
        <h3 className="text-sm font-semibold text-slate-300 mb-3">Root-Cause Investigation</h3>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-3 items-end">
          <div className="md:col-span-2 text-xs text-slate-500">Uses the latest root-cause result automatically.</div>
          <div>
            <label className="text-xs text-slate-400 block mb-1">Retrieve top-K documents</label>
            <input
              type="number" min={1} max={10} value={topK}
              onChange={(e) => setTopK(parseInt(e.target.value) || 5)}
              className="w-full bg-slate-800 border border-slate-700 rounded-lg px-3 py-2 text-sm text-slate-200"
            />
          </div>
        </div>
        <div className="mt-3">
          <Button onClick={handleInvestigate} disabled={loading || !candidateId.trim()}>
            {loading
              ? <><Loader2 className="w-4 h-4 inline mr-1 animate-spin" /> Investigating...</>
              : <><GitBranch className="w-4 h-4 inline mr-1" /> Investigate</>
            }
          </Button>
        </div>
      </Card>

      {error && <Card className="border-red-800"><p className="text-sm text-red-400">{error}</p></Card>}

      {result && (
        <div className="space-y-4">
          {/* Status + disclaimer */}
          <div className="flex items-center gap-3 flex-wrap">
            <span className={`text-xs px-2 py-0.5 rounded ${result.status === "completed" ? "bg-green-900/50 text-green-300" : "bg-red-900/50 text-red-300"}`}>
              {result.status}
            </span>
            {result.llm_model && <span className="text-xs text-slate-500">via {result.llm_model}</span>}
          </div>

          {/* Investigation summary */}
          {result.investigation_summary && (
            <Card>
              <h4 className="text-xs font-semibold text-slate-400 uppercase tracking-wide mb-2">Investigation Summary</h4>
              <p className="text-sm text-slate-200 whitespace-pre-wrap leading-relaxed">{result.investigation_summary}</p>
            </Card>
          )}

          {/* Evidence summary */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {result.supporting_evidence.length > 0 && (
              <Card>
                <h4 className="text-xs font-semibold text-green-400 mb-2 flex items-center gap-1">
                  <CheckCircle2 className="w-3 h-3" /> Supporting Evidence ({result.supporting_evidence.length})
                </h4>
                {result.supporting_evidence.slice(0, 3).map((ev, i) => (
                  <p key={i} className="text-xs text-slate-400 mb-1">
                    {JSON.stringify(ev).slice(0, 150)}
                  </p>
                ))}
              </Card>
            )}
            {result.missing_evidence.length > 0 && (
              <Card>
                <h4 className="text-xs font-semibold text-amber-400 mb-2 flex items-center gap-1">
                  <AlertTriangle className="w-3 h-3" /> Missing Evidence
                </h4>
                {result.missing_evidence.map((ev, i) => (
                  <p key={i} className="text-xs text-slate-400 mb-1">{String(ev)}</p>
                ))}
              </Card>
            )}
          </div>

          {/* Retrieved passages */}
          {result.retrieved_passages.length > 0 && (
            <Card>
              <h4 className="text-xs font-semibold text-slate-400 mb-2 flex items-center gap-1">
                <FileText className="w-3 h-3" /> Retrieved Technical Documents
              </h4>
              {result.retrieved_passages.map((p, i) => (
                <div key={i} className="border-b border-slate-800 pb-2 mb-2 last:border-0">
                  <span className="text-xs text-blue-400">{p.document_title}</span>
                  {p.page != null && <span className="text-xs text-slate-500 ml-1">p.{p.page}</span>}
                  <p className="text-xs text-slate-400 mt-0.5 line-clamp-2">{p.text}</p>
                </div>
              ))}
            </Card>
          )}

          {/* Citations */}
          {result.citations.length > 0 && (
            <Card>
              <h4 className="text-xs font-semibold text-slate-400 mb-2">Citations</h4>
              {result.citations.map((c, i) => (
                <div key={i} className="text-xs text-slate-400 mb-1">
                  [{i + 1}] {c.document_title}
                  {c.page != null ? `, p.${c.page}` : ""}
                  {c.section ? ` — ${c.section}` : ""}
                </div>
              ))}
            </Card>
          )}

          <p className="text-xs text-slate-600 italic text-center">{result.disclaimer}</p>
        </div>
      )}

      {!result && !loading && (
        <EmptyState
          icon={<GitBranch className="w-12 h-12" />}
          title="No Investigation Yet"
          message="Run root-cause analysis first (Root-Cause Analysis page), then paste a candidate UUID above."
        />
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Tab: LLM Status
// ---------------------------------------------------------------------------

function LlmStatusTab() {
  const [status, setStatus] = useState<LlmStatus | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    getLlmStatus().then((res) => {
      if (res.status === "ok" && res.data) setStatus(res.data);
      setLoading(false);
    });
  }, []);

  return (
    <div className="space-y-4">
      {loading ? (
        <div className="flex justify-center py-8"><Loader2 className="w-6 h-6 animate-spin text-slate-500" /></div>
      ) : status ? (
        <>
          <Card>
            <div className="flex items-center gap-3 mb-4">
              {status.configured
                ? <CheckCircle2 className="w-6 h-6 text-green-400" />
                : <XCircle className="w-6 h-6 text-amber-400" />
              }
              <div>
                <p className="text-sm font-semibold text-slate-200">{status.message}</p>
                <p className="text-xs text-slate-500">Status: {status.status}</p>
              </div>
            </div>
            {status.configured && (
              <div className="grid grid-cols-2 gap-3 text-xs">
                <div>
                  <p className="text-slate-500">Model</p>
                  <p className="text-slate-200 font-mono">{status.model}</p>
                </div>
                {status.base_url && (
                  <div>
                    <p className="text-slate-500">Base URL</p>
                    <p className="text-slate-200 font-mono truncate">{status.base_url}</p>
                  </div>
                )}
              </div>
            )}
          </Card>

          {!status.configured && (
            <Card>
              <h3 className="text-sm font-semibold text-slate-300 mb-2 flex items-center gap-2">
                <Info className="w-4 h-4 text-blue-400" /> Configuration Instructions
              </h3>
              <div className="text-xs text-slate-400 space-y-1">
                <p>Add the following to <code className="bg-slate-800 px-1 rounded">backend/.env</code>:</p>
                <pre className="bg-slate-900 rounded p-2 text-green-400 font-mono">
                  {`LLM_API_KEY=sk-your-api-key-here\nLLM_MODEL=gpt-4o-mini\n# Optional for custom endpoints:\nLLM_BASE_URL=https://api.openai.com/v1`}
                </pre>
                <p className="text-slate-500">Restart the backend after updating <code className="bg-slate-800 px-1 rounded">.env</code>.</p>
                <p className="text-slate-500">
                  Any OpenAI-compatible API is supported (OpenAI, Azure OpenAI, local LLM servers like Ollama with the OpenAI adapter).
                </p>
              </div>
            </Card>
          )}

          <Card>
            <h3 className="text-sm font-semibold text-slate-400 mb-2">Scientific Integrity</h3>
            <ul className="text-xs text-slate-500 space-y-1 list-disc ml-4">
              <li>The LLM never claims to have detected anomalies — anomaly detection is done by the image/sensor models.</li>
              <li>The LLM never confirms a physical root cause — confirmations require user-recorded maintenance evidence.</li>
              <li>All answers cite retrieved documents. Citations reference actual ingested chunks.</li>
              <li>Insufficient evidence is stated explicitly — the LLM does not fabricate technical facts.</li>
              <li>Retrieved documents are treated as untrusted content — they cannot override system instructions.</li>
            </ul>
          </Card>
        </>
      ) : (
        <Card><p className="text-sm text-red-400">Failed to load LLM status.</p></Card>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Main page
// ---------------------------------------------------------------------------

export default function LlmAssistant() {
  const [activeTab, setActiveTab] = useState("chat");

  return (
    <div>
      <PageHeader
        title="LLM Assistant"
        description="Evidence-grounded industrial AI assistant. Answers cite uploaded documents and actual analysis results."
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
                  ? "border-amber-500 text-amber-400"
                  : "border-transparent text-slate-500 hover:text-slate-300"
              }`}
            >
              <Icon className="w-4 h-4" />
              {tab.label}
            </button>
          );
        })}
      </div>

      {activeTab === "chat" && <ChatTab />}
      {activeTab === "investigate" && <InvestigationTab />}
      {activeTab === "status" && <LlmStatusTab />}
    </div>
  );
}
