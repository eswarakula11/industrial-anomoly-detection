import { useEffect } from "react";
import { getCurrentWorkflow } from "@/services/api";
import { useAppStore } from "@/stores/appStore";

export function useWorkflow(refreshKey: unknown = null) {
  const currentWorkflow = useAppStore((state) => state.currentWorkflow);
  const setCurrentWorkflow = useAppStore((state) => state.setCurrentWorkflow);

  useEffect(() => {
    let active = true;
    getCurrentWorkflow()
      .then((response: any) => {
        if (active && response?.status === "ok") setCurrentWorkflow(response.data);
      })
      .catch(() => undefined);
    return () => { active = false; };
  }, [refreshKey, setCurrentWorkflow]);

  return {
    workflow: currentWorkflow,
    datasetId: currentWorkflow?.dataset?.id || "",
    validation: currentWorkflow?.validation || null,
    analyses: currentWorkflow?.analyses || {},
    graph: currentWorkflow?.graph || null,
    rootCauses: currentWorkflow?.root_causes || [],
  };
}
