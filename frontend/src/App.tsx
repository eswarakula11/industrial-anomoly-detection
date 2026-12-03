/** Main app with routes for the available modules. */

import { Routes, Route, Navigate } from "react-router-dom";
import { RequireAuth } from "@/components/auth/RequireAuth";
import { Layout } from "@/components/layout/Layout";
import Login from "@/pages/Login";
import Dashboard from "@/pages/Dashboard";
import DatasetManagement from "@/pages/DatasetManagement";
import AnomalyDetection from "@/pages/AnomalyDetection";
import ImageAnomalyDetection from "@/pages/ImageAnomalyDetection";
import SensorAnalysis from "@/pages/SensorAnalysis";
import TextAnalysis from "@/pages/TextAnalysis";
import MultimodalAnalysis from "@/pages/MultimodalAnalysis";
import KnowledgeGraphExplorer from "@/pages/KnowledgeGraphExplorer";
import RootCauseAnalysis from "@/pages/RootCauseAnalysis";
import Explainability from "@/pages/Explainability";
import RagKnowledgeBase from "@/pages/RagKnowledgeBase";
import LlmAssistant from "@/pages/LlmAssistant";
import ExperimentComparison from "@/pages/ExperimentComparison";
import Reports from "@/pages/Reports";
import Settings from "@/pages/Settings";

function App() {
  return (
    <Routes>
      <Route path="/login" element={<Login />} />
      <Route element={<RequireAuth />}>
        <Route element={<Layout />}>
          <Route path="/" element={<Dashboard />} />
          <Route path="/anomaly-detection" element={<AnomalyDetection />} />
          <Route path="/datasets" element={<DatasetManagement />} />
          <Route path="/image-detection" element={<ImageAnomalyDetection />} />
          <Route path="/sensor-analysis" element={<SensorAnalysis />} />
          <Route path="/text-analysis" element={<TextAnalysis />} />
          <Route path="/multimodal" element={<MultimodalAnalysis />} />
          <Route path="/knowledge-graph" element={<KnowledgeGraphExplorer />} />
          <Route path="/root-cause" element={<RootCauseAnalysis />} />
          <Route path="/explainability" element={<Explainability />} />
          <Route path="/rag" element={<RagKnowledgeBase />} />
          <Route path="/llm-assistant" element={<LlmAssistant />} />
          <Route path="/experiments" element={<ExperimentComparison />} />
          <Route path="/reports" element={<Reports />} />
          <Route path="/settings" element={<Settings />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Route>
      </Route>
    </Routes>
  );
}

export default App;
