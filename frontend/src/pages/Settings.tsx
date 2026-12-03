/** Settings page — displays backend configuration and connection status. */

import { useEffect, useState } from "react";
import { PageHeader } from "@/components/ui/PageHeader";
import { Card } from "@/components/ui/Card";
import { Button } from "@/components/ui/Button";
import { checkHealth } from "@/services/api";
import { useAppStore } from "@/stores/appStore";

export default function Settings() {
  const [status, setStatus] = useState<string>("Checking...");
  const setBackendOnline = useAppStore((s) => s.setBackendOnline);

  const checkConnection = async () => {
    try {
      const res: any = await checkHealth();
      if (res?.status === "ok") {
        setStatus("Connected");
        setBackendOnline(true);
      } else {
        setStatus("Error");
        setBackendOnline(false);
      }
    } catch {
      setStatus("Backend offline — start the backend server");
      setBackendOnline(false);
    }
  };

  useEffect(() => { checkConnection(); }, [setBackendOnline]);

  return (
    <div>
      <PageHeader
        title="Settings"
        description="Backend connection status and configuration overview."
      />

      <div className="space-y-4 max-w-2xl">
        <Card>
          <h3 className="text-sm font-semibold text-slate-300 mb-2">Backend Connection</h3>
          <p className="text-sm text-slate-400 mb-3">{status}</p>
          <Button variant="secondary" onClick={checkConnection}>Recheck Connection</Button>
        </Card>

        <Card>
          <h3 className="text-sm font-semibold text-slate-300 mb-2">Configuration</h3>
          <div className="space-y-2 text-sm text-slate-400">
            <div className="flex justify-between"><span>Backend URL</span><span className="font-mono text-slate-300">http://localhost:8000</span></div>
            <div className="flex justify-between"><span>Frontend URL</span><span className="font-mono text-slate-300">http://localhost:5173</span></div>
            <div className="flex justify-between"><span>API Docs</span><span className="font-mono text-slate-300">http://localhost:8000/docs</span></div>
            <div className="flex justify-between"><span>Database</span><span className="font-mono text-slate-300">PostgreSQL (configured via .env)</span></div>
            <div className="flex justify-between"><span>LLM</span><span className="font-mono text-slate-300">Configured via .env (LLM_API_KEY)</span></div>
          </div>
          <p className="text-xs text-slate-500 mt-4">
            Backend settings are configured in <code className="text-slate-400">backend/.env</code>.
            Copy <code className="text-slate-400">backend/.env.example</code> to <code className="text-slate-400">backend/.env</code> and edit as needed.
          </p>
        </Card>
      </div>
    </div>
  );
}
