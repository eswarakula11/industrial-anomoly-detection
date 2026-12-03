/** Top header bar. */

import { useState } from "react";
import { Circle, LogOut, Menu } from "lucide-react";
import { useAuth } from "@/contexts/AuthContext";
import { useAppStore } from "@/stores/appStore";

export function Header() {
  const toggleSidebar = useAppStore((s) => s.toggleSidebar);
  const backendOnline = useAppStore((s) => s.backendOnline);
  const { user, signOut } = useAuth();
  const [signOutError, setSignOutError] = useState("");

  const handleSignOut = async () => {
    setSignOutError("");
    try {
      await signOut();
    } catch {
      setSignOutError("Sign out failed. Please try again.");
    }
  };

  return (
    <header className="h-14 bg-industrial-panel border-b border-industrial-border flex items-center px-4 gap-4">
      <button onClick={toggleSidebar} className="p-2 hover:bg-industrial-border rounded-lg text-slate-300">
        <Menu className="w-5 h-5" />
      </button>
      <h1 className="text-lg font-semibold text-white flex-1">
        Industrial AI — Anomaly Detection & Root-Cause Analysis
      </h1>
      {signOutError && <span role="alert" className="text-xs text-red-400">{signOutError}</span>}
      <div className="hidden max-w-48 truncate text-xs text-slate-400 sm:block" title={user?.email ?? undefined}>
        {user?.displayName || user?.email}
      </div>
      <button
        onClick={handleSignOut}
        className="flex items-center gap-1 rounded-lg px-2 py-1.5 text-xs text-slate-300 hover:bg-industrial-border hover:text-white"
        title="Sign out"
        aria-label="Sign out"
      >
        <LogOut className="h-4 w-4" />
        <span className="hidden md:inline">Sign out</span>
      </button>
      <div className="flex items-center gap-2 text-sm text-slate-400">
        <Circle className={`w-3 h-3 ${backendOnline ? "text-green-500 fill-green-500" : "text-red-500 fill-red-500"}`} />
        {backendOnline ? "Backend Online" : "Backend Offline"}
      </div>
    </header>
  );
}
