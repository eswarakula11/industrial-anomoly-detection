import { useState } from "react";
import { Network } from "lucide-react";
import { Button } from "@/components/ui/Button";
import { ArchitectureGraph } from "./ArchitectureGraph";

export function ArchitectureButton({ modelId, modelName }: { modelId?: string; modelName?: string }) {
  const [open, setOpen] = useState(false);
  return (
    <>
      <Button variant="secondary" onClick={() => setOpen(true)}>
        <Network className="w-4 h-4 inline mr-1" /> View Neural Network Architecture
      </Button>
      {open && <ArchitectureGraph modelId={modelId || ""} modelName={modelName} onClose={() => setOpen(false)} />}
    </>
  );
}
