import { useState } from "react";
import { fetchAPI } from "../../lib/api";

export interface GridResult {
  C_values: number[];
  gamma_values: number[];
  validation_scores: number[][]; // rows = C, cols = gamma
  train_scores: number[][];
  best_params: { C: number; gamma: number };
  best_score: number;
  cv_folds: number;
  n_samples: number;
}

/** White (low accuracy) -> deep blue (high), clamped to the 0.5..1 range that matters for binary tasks. */
function cellColor(score: number) {
  const t = Math.min(1, Math.max(0, (score - 0.5) / 0.5));
  const l = 97 - t * 60;
  return `hsl(217 80% ${l}%)`;
}

export default function HyperparamHeatmapViz() {
  const [dataset, setDataset] = useState<"moons" | "circles">("moons");
  const [noise, setNoise] = useState(0.25);
  const [view, setView] = useState<"validation" | "train">("validation");
  const [result, setResult] = useState<GridResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const run = async () => {
    setLoading(true);
    setError("");
    try {
      setResult(await fetchAPI<GridResult>("/api/models/hyperparam-grid", { dataset, noise }));
    } catch (e) {
      console.error(e);
      setError("格點搜尋失敗，請稍後再試");
    }
    setLoading(false);
  };

  const matrix = result ? (view === "validation" ? result.validation_scores : result.train_scores) : [];

  return (
    <div className="space-y-4">
      <h3 className="text-lg font-semibold">超參數搜尋熱力圖 Grid Search Heatmap</h3>
      <p className="text-sm text-gray-500">
        以 RBF 核 SVM 對 C × gamma 做格點搜尋（{result?.cv_folds ?? 3} 折交叉驗證）。切換「訓練／驗證」比較兩張圖：訓練分數高、驗證分數低的格子就是過擬合。
      </p>
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
        <div>
          <label htmlFor="grid-dataset" className="block text-sm text-gray-600 mb-1">資料集</label>
          <select id="grid-dataset" value={dataset} onChange={(e) => setDataset(e.target.value as typeof dataset)}
            className="w-full border border-gray-200 rounded px-2 py-1.5 text-sm">
            <option value="moons">雙月形 moons</option>
            <option value="circles">同心圓 circles</option>
          </select>
        </div>
        <div>
          <label htmlFor="grid-noise" className="block text-sm text-gray-600 mb-1">資料噪聲: {noise.toFixed(2)}</label>
          <input id="grid-noise" type="range" min="0" max="0.5" step="0.05" value={noise}
            onChange={(e) => setNoise(+e.target.value)} className="w-full" />
        </div>
        <div className="flex items-end">
          <button onClick={run} disabled={loading}
            className="w-full px-4 py-2 bg-blue-500 text-white rounded-lg text-sm font-medium hover:bg-blue-600 disabled:opacity-50">
            {loading ? "搜尋中..." : "執行格點搜尋"}
          </button>
        </div>
      </div>
      {error && <p role="alert" className="text-sm text-red-600">{error}</p>}
      {result && (
        <div className="border border-gray-200 rounded-lg p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div role="radiogroup" aria-label="分數類型" className="inline-flex rounded-lg border border-gray-200 overflow-hidden text-sm">
              {(["validation", "train"] as const).map((v) => (
                <button key={v} role="radio" aria-checked={view === v} onClick={() => setView(v)}
                  className={`px-3 py-1 ${view === v ? "bg-blue-500 text-white" : "bg-white text-gray-600"}`}>
                  {v === "validation" ? "驗證分數" : "訓練分數"}
                </button>
              ))}
            </div>
            <p className="text-sm text-gray-700">
              最佳：C = <strong>{result.best_params.C}</strong>，gamma = <strong>{result.best_params.gamma}</strong>，
              驗證準確率 <strong>{(result.best_score * 100).toFixed(1)}%</strong>
            </p>
          </div>
          <div className="overflow-x-auto">
            <table className="mx-auto border-separate border-spacing-1 text-xs" aria-label={view === "validation" ? "驗證準確率熱力圖" : "訓練準確率熱力圖"}>
              <thead>
                <tr>
                  <th className="px-2 text-gray-500 font-normal">C ＼ gamma</th>
                  {result.gamma_values.map((g) => <th key={g} scope="col" className="px-2 text-gray-600">{g}</th>)}
                </tr>
              </thead>
              <tbody>
                {result.C_values.map((c, i) => (
                  <tr key={c}>
                    <th scope="row" className="px-2 text-right text-gray-600">{c}</th>
                    {result.gamma_values.map((g, j) => {
                      const s = matrix[i][j];
                      const best = c === result.best_params.C && g === result.best_params.gamma;
                      return (
                        <td key={g} title={`C=${c}, gamma=${g}：訓練 ${(result.train_scores[i][j] * 100).toFixed(1)}%／驗證 ${(result.validation_scores[i][j] * 100).toFixed(1)}%`}
                          className={`w-16 h-10 text-center rounded ${best ? "ring-2 ring-amber-500" : ""}`}
                          style={{ background: cellColor(s), color: s > 0.8 ? "white" : "#1f2937" }}>
                          {(s * 100).toFixed(1)}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="text-xs text-gray-500">
            數字為準確率（%），金框為驗證分數最佳的組合。右下角（C、gamma 都很大）常見訓練 ≈ 100% 但驗證下降，模型在「背答案」。
          </p>
        </div>
      )}
    </div>
  );
}
