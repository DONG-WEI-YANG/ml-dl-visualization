import { useState } from "react";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
} from "recharts";
import { fetchAPI } from "../../lib/api";
import ShapBeeswarm, { type ShapResult } from "./ShapBeeswarm";

const CLASS_NAMES = ["setosa", "versicolor", "virginica"];

// Simplified iris-like data for demo
function generateIrisLikeData() {
  const X: number[][] = [];
  const y: number[] = [];
  const featureNames = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
  ];
  for (let i = 0; i < 150; i++) {
    const cls = i < 50 ? 0 : i < 100 ? 1 : 2;
    X.push([
      5 + cls * 0.5 + (Math.random() - 0.5),
      3 + (Math.random() - 0.5) * 0.8,
      1.5 + cls * 2 + (Math.random() - 0.5),
      0.3 + cls * 0.8 + (Math.random() - 0.5) * 0.3,
    ]);
    y.push(cls);
  }
  return { X, y, featureNames };
}

export default function FeatureImportanceViz() {
  const [modelType, setModelType] = useState("random_forest");
  const [maxDepth, setMaxDepth] = useState(5);
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const [result, setResult] = useState<any>(null);
  const [loading, setLoading] = useState(false);
  const [targetClass, setTargetClass] = useState(2);
  const [shap, setShap] = useState<ShapResult | null>(null);
  const [error, setError] = useState("");

  const run = async () => {
    setLoading(true);
    setError("");
    try {
      const { X, y, featureNames } = generateIrisLikeData();
      const body = { X, y, model_type: modelType, max_depth: maxDepth, feature_names: featureNames };
      // Same data and model settings for both views, so the global ranking and
      // the per-sample SHAP spread can be compared directly.
      const [data, shapData] = await Promise.all([
        fetchAPI<Record<string, unknown>>("/api/models/tree", body),
        fetchAPI<ShapResult>("/api/models/shap", { ...body, n_estimators: 50, target_class: targetClass }),
      ]);
      setResult({ ...data, featureNames });
      setShap(shapData);
    } catch (e) {
      console.error(e);
      setError("計算失敗，請稍後再試");
    }
    setLoading(false);
  };

  const chartData = result
    ? result.featureNames
        .map((name: string, i: number) => ({
          name,
          importance: +(result.feature_importances[i] * 100).toFixed(1),
        }))
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        .sort((a: any, b: any) => b.importance - a.importance)
    : [];

  return (
    <div className="space-y-4">
      <h3 className="text-lg font-semibold">
        特徵重要度 Feature Importance
      </h3>
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
        <div>
          <label className="block text-sm text-gray-600 mb-1">模型</label>
          <select
            value={modelType}
            onChange={(e) => setModelType(e.target.value)}
            className="w-full border border-gray-200 rounded px-2 py-1.5 text-sm"
          >
            <option value="decision_tree">Decision Tree</option>
            <option value="random_forest">Random Forest</option>
            <option value="gradient_boosting">GBDT</option>
          </select>
        </div>
        <div>
          <label className="block text-sm text-gray-600 mb-1">
            max_depth = {maxDepth}
          </label>
          <input
            type="range"
            min="1"
            max="15"
            value={maxDepth}
            onChange={(e) => setMaxDepth(+e.target.value)}
            className="w-full"
          />
        </div>
        <div>
          <label htmlFor="shap-class" className="block text-sm text-gray-600 mb-1">SHAP 解釋類別</label>
          <select id="shap-class" value={targetClass} onChange={(e) => setTargetClass(+e.target.value)}
            className="w-full border border-gray-200 rounded px-2 py-1.5 text-sm">
            {CLASS_NAMES.map((name, i) => <option key={name} value={i}>{name}</option>)}
          </select>
        </div>
      </div>
      <button
        onClick={run}
        disabled={loading}
        className="px-4 py-2 bg-blue-500 text-white rounded-lg text-sm font-medium hover:bg-blue-600 disabled:opacity-50"
      >
        {loading ? "計算中..." : "計算特徵重要度與 SHAP"}
      </button>
      {error && <p role="alert" className="text-sm text-red-600">{error}</p>}
      {result && (
        <div className="border border-gray-200 rounded-lg p-4">
          <p className="text-sm text-gray-600 mb-2">
            準確率: <strong>{(result.accuracy * 100).toFixed(1)}%</strong>
          </p>
          <ResponsiveContainer width="100%" height={200}>
            <BarChart data={chartData} layout="vertical">
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis type="number" unit="%" />
              <YAxis dataKey="name" type="category" width={100} />
              <Tooltip />
              <Bar
                dataKey="importance"
                fill="#7c3aed"
                radius={[0, 4, 4, 0]}
              />
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}
      {shap && (
        <div className="border border-gray-200 rounded-lg p-4 space-y-2">
          <h4 className="text-sm font-semibold text-gray-800">SHAP 蜂群圖 SHAP Beeswarm</h4>
          <p className="text-xs text-gray-500">
            特徵重要度只告訴你「整體上誰重要」；SHAP 則顯示每個樣本上，該特徵把「{CLASS_NAMES[shap.target_class]}」的機率推高或拉低多少。
          </p>
          <ShapBeeswarm data={shap} classLabel={CLASS_NAMES[shap.target_class]} />
        </div>
      )}
    </div>
  );
}
