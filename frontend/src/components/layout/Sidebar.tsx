/** Sidebar navigation component. */

import { NavLink } from "react-router-dom";
import {
  LayoutDashboard,
  Database,
  Image,
  Activity,
  FileText,
  Layers,
  Network,
  GitBranch,
  Brain,
  BookOpen,
  MessageSquare,
  GitCompare,
  FileBarChart,
  Settings,
  AlertTriangle,
} from "lucide-react";
import { useAppStore } from "@/stores/appStore";

const NAV_ITEMS = [
  { to: "/", label: "Dashboard", icon: LayoutDashboard },
  { to: "/anomaly-detection", label: "Anomaly Detection", icon: AlertTriangle },
  { to: "/datasets", label: "Dataset Management", icon: Database },
  { to: "/image-detection", label: "Image Anomaly Detection", icon: Image },
  { to: "/sensor-analysis", label: "Machine Sensor Analysis", icon: Activity },
  { to: "/text-analysis", label: "Industrial Text Analysis", icon: FileText },
  { to: "/multimodal", label: "Multimodal Analysis", icon: Layers },
  { to: "/knowledge-graph", label: "Knowledge Graph Explorer", icon: Network },
  { to: "/root-cause", label: "Root-Cause Analysis", icon: GitBranch },
  { to: "/explainability", label: "Explainability", icon: Brain },
  { to: "/rag", label: "RAG Knowledge Base", icon: BookOpen },
  { to: "/llm-assistant", label: "LLM Assistant", icon: MessageSquare },
  { to: "/experiments", label: "Experiment Comparison", icon: GitCompare },
  { to: "/reports", label: "Reports", icon: FileBarChart },
  { to: "/settings", label: "Settings", icon: Settings },
];

export function Sidebar() {
  const collapsed = useAppStore((s) => s.sidebarCollapsed);

  return (
    <aside className={`h-full bg-industrial-panel border-r border-industrial-border transition-all duration-200 ${collapsed ? "w-16" : "w-64"}`}>
      <nav className="flex flex-col gap-1 p-2 overflow-y-auto h-full">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          return (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.to === "/"}
              className={({ isActive }) =>
                `flex items-center gap-3 px-3 py-2 rounded-lg text-sm transition-colors ${
                  isActive
                    ? "bg-industrial-accent text-white font-medium"
                    : "text-slate-300 hover:bg-industrial-border hover:text-white"
                }`
              }
              title={collapsed ? item.label : undefined}
            >
              <Icon className="w-5 h-5 flex-shrink-0" />
              {!collapsed && <span className="truncate">{item.label}</span>}
            </NavLink>
          );
        })}
      </nav>
    </aside>
  );
}
