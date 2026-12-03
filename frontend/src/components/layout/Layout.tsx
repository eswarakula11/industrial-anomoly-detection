/** Main layout shell: sidebar + header + content area. */

import { Outlet } from "react-router-dom";
import { Sidebar } from "./Sidebar";
import { Header } from "./Header";
import { useEffect } from "react";
import { getCurrentWorkflow, checkHealth } from "@/services/api";
import { useAppStore } from "@/stores/appStore";

export function Layout() {
  const setBackendOnline = useAppStore((s) => s.setBackendOnline);
  const setCurrentWorkflow = useAppStore((s) => s.setCurrentWorkflow);

  useEffect(() => {
    let active = true;

    const checkConnection = async () => {
      try {
        const response: any = await checkHealth();
        if (active) {
          setBackendOnline(response?.status === "ok");
        }
      } catch {
        if (active) {
          setBackendOnline(false);
        }
      }
    };

    checkConnection();
    const interval = window.setInterval(checkConnection, 15000);

    return () => {
      active = false;
      window.clearInterval(interval);
    };
  }, [setBackendOnline]);

  useEffect(() => {
    let active = true;
    getCurrentWorkflow()
      .then((response: any) => {
        if (active && response?.status === "ok") setCurrentWorkflow(response.data);
      })
      .catch(() => undefined);
    return () => { active = false; };
  }, [setCurrentWorkflow]);

  return (
    <div className="flex h-screen bg-industrial-dark">
      <Sidebar />
      <div className="flex-1 flex flex-col overflow-hidden">
        <Header />
        <main className="flex-1 overflow-y-auto p-6">
          <Outlet />
        </main>
      </div>
    </div>
  );
}
