/** Global application state via Zustand. */

import { create } from "zustand";
import { persist } from "zustand/middleware";
import type { Dataset } from "@/types";

interface AppState {
  // Navigation
  sidebarCollapsed: boolean;
  toggleSidebar: () => void;

  // Datasets cache
  datasets: Dataset[];
  setDatasets: (datasets: Dataset[]) => void;

  // Backend status
  backendOnline: boolean;
  setBackendOnline: (online: boolean) => void;

  // Central workflow state
  currentWorkflow: any | null;
  setCurrentWorkflow: (workflow: any | null) => void;
  activeDatasetId: string;
  setActiveDatasetId: (datasetId: string) => void;

  // Page result cache — survives route navigation
  pageCache: Record<string, any>;
  setPageCache: (page: string, value: any) => void;
  getPageCache: (page: string) => any;
}

export const useAppStore = create<AppState>()(persist<AppState>(
  (set, get) => ({
    sidebarCollapsed: false,
    toggleSidebar: () => set((s) => ({ sidebarCollapsed: !s.sidebarCollapsed })),

    datasets: [],
    setDatasets: (datasets) => set({ datasets }),

    backendOnline: false,
    setBackendOnline: (backendOnline) => set({ backendOnline }),

    currentWorkflow: null,
    setCurrentWorkflow: (currentWorkflow) => set({
      currentWorkflow,
      activeDatasetId: currentWorkflow?.dataset?.id || "",
    }),
    activeDatasetId: "",
    setActiveDatasetId: (activeDatasetId) => set({ activeDatasetId }),

    pageCache: {},
    setPageCache: (page, value) => set((state) => ({
      pageCache: { ...state.pageCache, [page]: value },
    })),
    getPageCache: (page) => get().pageCache[page],
  }),
  {
    name: "app-storage", // name of the item in the storage (must be unique)
    // getStorage: () => sessionStorage, // (optional) by default the 'local' storage is used
  }
));
