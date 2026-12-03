/** Dataset Management page — upload, inspect, map columns, validate. */

import { useState, useRef, useEffect } from "react";
import { Database, Upload, Trash2, FileSpreadsheet, Settings2, ArrowRight } from "lucide-react";
import { PageHeader } from "@/components/ui/PageHeader";
import { Card } from "@/components/ui/Card";
import { Button } from "@/components/ui/Button";
import { EmptyState } from "@/components/empty-state/EmptyState";
import { listDatasets, uploadDataset, deleteDataset, getDataset, saveMappings, getCurrentWorkflow } from "@/services/api";
import { useAppStore } from "@/stores/appStore";
import type { Dataset, DatasetDetail } from "@/types";

const COLUMN_ROLES = [
  { role: "machine_id", label: "Machine ID" },
  { role: "component_id", label: "Component ID" },
  { role: "sensor_id", label: "Sensor ID" },
  { role: "timestamp", label: "Timestamp" },
  { role: "anomaly_label", label: "Anomaly Label" },
  { role: "defect_label", label: "Defect Label" },
  { role: "image_path", label: "Image Path" },
  { role: "inspection_id", label: "Inspection ID" },
  { role: "event_id", label: "Event ID" },
  { role: "maintenance_description", label: "Maintenance Description" },
  { role: "fault_description", label: "Fault Description" },
  { role: "maintenance_action", label: "Maintenance Action" },
  { role: "root_cause_label", label: "Root-Cause Label" },
];

export default function DatasetManagement() {
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [loading, setLoading] = useState(true);
  const [uploading, setUploading] = useState(false);
  const [datasetName, setDatasetName] = useState("");
  const [uploadError, setUploadError] = useState("");
  const [selectedDataset, setSelectedDataset] = useState<DatasetDetail | null>(null);
  const [mappings, setMappings] = useState<Record<string, string>>({});
  const fileRef = useRef<HTMLInputElement>(null);

  const fetchDatasets = () => {
    setLoading(true);
    listDatasets()
      .then((res: any) => setDatasets(res?.data ?? []))
      .catch(() => setDatasets([]))
      .finally(() => setLoading(false));
  };

  useEffect(() => { fetchDatasets(); }, []);

  const handleUpload = async () => {
    const files = fileRef.current?.files;
    if (!files || files.length === 0) {
      setUploadError("Choose at least one file before uploading.");
      return;
    }
    if (!datasetName.trim()) {
      setUploadError("Enter a dataset name before uploading.");
      return;
    }
    setUploading(true);
    setUploadError("");
    try {
      await uploadDataset(Array.from(files), datasetName.trim());
      fetchDatasets();
      try {
        const workflowRes: any = await getCurrentWorkflow();
        if (workflowRes?.status === "ok") {
          useAppStore.getState().setCurrentWorkflow(workflowRes.data);
        }
      } catch { /* workflow refresh is best-effort */ }
      setDatasetName("");
      if (fileRef.current) fileRef.current.value = "";
    } catch (e: any) {
      const message = e?.error?.message || e?.message || "Upload failed. Please check the file and try again.";
      setUploadError(message);
      console.error("Upload failed:", e);
    } finally {
      setUploading(false);
    }
  };

  const handleSelect = async (id: string) => {
    try {
      const res: any = await getDataset(id);
      const detail = res?.data;
      setSelectedDataset(detail);
      const existing: Record<string, string> = {};
      detail?.mappings?.forEach((m: any) => { existing[m.role] = m.column_name; });
      setMappings(existing);
    } catch (e) { console.error(e); }
  };

  const handleSaveMappings = async () => {
    if (!selectedDataset) return;
    try {
      await saveMappings(selectedDataset.id, mappings);
      handleSelect(selectedDataset.id);
      fetchDatasets();
    } catch (e) { console.error(e); }
  };

  const handleDelete = async (id: string) => {
    if (!confirm("Delete this dataset and all its files?")) return;
    try {
      await deleteDataset(id);
      setSelectedDataset(null);
      fetchDatasets();
    } catch (e) { console.error(e); }
  };

  return (
    <div>
      <PageHeader
        title="Dataset Management"
        description="Upload, inspect, map columns, and validate your datasets."
      />

      <Card className="mb-6">
        <div className="flex items-center gap-4">
          <div className="flex-1 space-y-3">
            <input
              type="text"
              value={datasetName}
              onChange={(event) => setDatasetName(event.target.value)}
              placeholder="Dataset name"
              className="block w-full rounded-lg border border-industrial-border bg-industrial-dark px-3 py-2 text-sm text-slate-200 placeholder-slate-500"
            />
            <input ref={fileRef} type="file" multiple className="block w-full text-sm text-slate-400 file:mr-4 file:py-2 file:px-4 file:rounded-lg file:border-0 file:bg-industrial-accent file:text-white file:cursor-pointer" />
            <p className="text-xs text-slate-500">
              Supports: JPG, PNG, TIFF, BMP (images) | CSV, XLSX, JSON, Parquet (data) | TXT, DOCX, PDF (text)
            </p>
            {uploadError && <p className="text-sm text-red-400">{uploadError}</p>}
          </div>
          <Button onClick={handleUpload} disabled={uploading || !datasetName.trim()}>
            {uploading ? "Uploading..." : <><Upload className="w-4 h-4 inline mr-1" /> Upload</>}
          </Button>
        </div>
      </Card>

      {loading ? (
        <div className="text-center py-12 text-slate-400">Loading datasets...</div>
      ) : datasets.length === 0 && !selectedDataset ? (
        <EmptyState
          icon={<Database className="w-12 h-12" />}
          title="No Datasets Uploaded"
          message="Upload your image, sensor, or text files above. The system will auto-inspect the schema and let you map columns. See DATA_FORMAT_GUIDE.md for supported formats."
        />
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          <div className="lg:col-span-1">
            <Card>
              <h3 className="text-sm font-semibold text-slate-300 mb-3">Datasets</h3>
              <div className="space-y-2">
                {datasets.map((d) => (
                  <div
                    key={d.id}
                    className={`p-3 rounded-lg cursor-pointer transition-colors ${selectedDataset?.id === d.id ? "bg-industrial-accent/20 border border-industrial-accent" : "bg-industrial-dark hover:bg-industrial-border"}`}
                    onClick={() => handleSelect(d.id)}
                  >
                    <div className="flex items-center justify-between">
                      <div>
                        <span className="text-sm text-white font-medium">{d.name}</span>
                        <span className="text-xs text-slate-500 ml-2">({d.type})</span>
                      </div>
                      <button onClick={(e) => { e.stopPropagation(); handleDelete(d.id); }} className="text-slate-500 hover:text-red-400">
                        <Trash2 className="w-4 h-4" />
                      </button>
                    </div>
                    <div className="text-xs text-slate-500 mt-1">{d.n_files} files · {d.n_records} records · {d.status}</div>
                  </div>
                ))}
              </div>
            </Card>
          </div>

          <div className="lg:col-span-2">
            {selectedDataset ? (
              <div className="space-y-4">
                <Card>
                  <h3 className="text-sm font-semibold text-slate-300 mb-3">Files</h3>
                  <div className="space-y-1">
                    {selectedDataset.files?.map((f) => (
                      <div key={f.id} className="flex items-center gap-2 text-sm text-slate-400 py-1">
                        <FileSpreadsheet className="w-4 h-4 text-slate-500" />
                        {f.filename} ({f.file_type}, {(f.file_size / 1024).toFixed(1)} KB)
                      </div>
                    ))}
                  </div>
                </Card>

                {selectedDataset.columns?.length > 0 && (
                  <Card>
                    <h3 className="text-sm font-semibold text-slate-300 mb-3">Schema Inspection</h3>
                    <div className="overflow-x-auto">
                      <table className="w-full text-sm">
                        <thead>
                          <tr className="text-slate-400 border-b border-industrial-border">
                            <th className="text-left py-2 px-2">Column</th>
                            <th className="text-left py-2 px-2">Type</th>
                            <th className="text-right py-2 px-2">Missing</th>
                            <th className="text-right py-2 px-2">Unique</th>
                            <th className="text-left py-2 px-2">Suggested Role</th>
                          </tr>
                        </thead>
                        <tbody>
                          {selectedDataset.columns.map((c) => (
                            <tr key={c.id} className="border-b border-industrial-border/50 text-slate-300">
                              <td className="py-2 px-2 font-mono text-xs">{c.column_name}</td>
                              <td className="py-2 px-2 text-slate-400">{c.dtype}</td>
                              <td className="py-2 px-2 text-right text-slate-400">{c.n_missing}</td>
                              <td className="py-2 px-2 text-right text-slate-400">{c.n_unique}</td>
                              <td className="py-2 px-2 text-slate-500 text-xs">{c.suggested_role || "-"}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </Card>
                )}

                <Card>
                  <div className="flex items-center gap-2 mb-3">
                    <Settings2 className="w-4 h-4 text-industrial-accent" />
                    <h3 className="text-sm font-semibold text-slate-300">Column Mapping</h3>
                  </div>
                  <p className="text-xs text-slate-500 mb-4">
                    Map your columns to roles. Suggestions are heuristic — please confirm or override.
                  </p>
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                    {COLUMN_ROLES.map(({ role, label }) => (
                      <div key={role}>
                        <label className="text-xs text-slate-400 block mb-1">{label}</label>
                        <select
                          value={mappings[role] || "none"}
                          onChange={(e) => setMappings({ ...mappings, [role]: e.target.value })}
                          className="w-full bg-industrial-dark border border-industrial-border rounded-lg px-2 py-1.5 text-sm text-slate-200"
                        >
                          <option value="none">— none —</option>
                          {selectedDataset.columns?.map((c) => (
                            <option key={c.id} value={c.column_name}>{c.column_name}</option>
                          ))}
                        </select>
                      </div>
                    ))}
                  </div>
                  <div className="mt-4">
                    <Button onClick={handleSaveMappings}>
                      <ArrowRight className="w-4 h-4 inline mr-1" /> Save Mappings
                    </Button>
                  </div>
                </Card>
              </div>
            ) : (
              <Card>
                <p className="text-sm text-slate-500 text-center py-8">Select a dataset to view details.</p>
              </Card>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
