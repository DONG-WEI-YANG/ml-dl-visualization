import { afterEach, describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen, within } from "@testing-library/react";
import FeatureImportanceViz from "../FeatureImportanceViz";
import HyperparamHeatmapViz from "../HyperparamHeatmapViz";
import { fetchAPI } from "../../../lib/api";

vi.mock("recharts", async (importOriginal) => {
  const mod = await importOriginal<typeof import("recharts")>();
  // jsdom has no layout, so give the responsive wrapper a fixed size.
  return { ...mod, ResponsiveContainer: ({ children }: { children: React.ReactNode }) => <div style={{ width: 400, height: 200 }}>{children}</div> };
});

const shap = {
  feature_names: ["sepal_length", "sepal_width", "petal_length", "petal_width"],
  target_class: 2,
  base_value: 0.33,
  shap_values: [[0.01, 0.0, 0.3, 0.2], [-0.02, 0.01, -0.2, -0.1]],
  feature_values: [[0.5, 0.5, 1, 1], [0.2, 0.4, 0, 0]],
  mean_abs_shap: [0.015, 0.005, 0.25, 0.15],
};
const grid = {
  C_values: [0.1, 1], gamma_values: [0.1, 1],
  validation_scores: [[0.8, 0.85], [0.9, 0.7]],
  train_scores: [[0.8, 0.86], [0.92, 1.0]],
  best_params: { C: 1, gamma: 0.1 }, best_score: 0.9, cv_folds: 3, n_samples: 200,
};

vi.mock("../../../lib/api", async (importOriginal) => {
  const mod = await importOriginal<typeof import("../../../lib/api")>();
  return {
    ...mod,
    fetchAPI: vi.fn((path: string) => {
      if (path === "/api/models/tree") return Promise.resolve({ accuracy: 0.97, feature_importances: [0.1, 0.05, 0.5, 0.35] });
      if (path === "/api/models/shap") return Promise.resolve(shap);
      return Promise.resolve(grid);
    }),
  };
});

afterEach(() => vi.mocked(fetchAPI).mockClear());

describe("week 8 SHAP beeswarm", () => {
  it("requests SHAP for the chosen class and orders rows by mean |SHAP|", async () => {
    render(<FeatureImportanceViz />);
    fireEvent.change(screen.getByLabelText("SHAP 解釋類別"), { target: { value: "0" } });
    fireEvent.click(screen.getByRole("button", { name: /計算特徵重要度/ }));

    const chart = await screen.findByRole("img", { name: /SHAP 蜂群圖/ });
    const shapCall = vi.mocked(fetchAPI).mock.calls.find(([p]) => p === "/api/models/shap");
    expect(shapCall?.[1]).toMatchObject({ target_class: 0, model_type: "random_forest" });
    const labels = [...chart.querySelectorAll("text")].map((t) => t.textContent);
    expect(labels.indexOf("petal_length")).toBeLessThan(labels.indexOf("petal_width"));
    expect(labels.indexOf("petal_width")).toBeLessThan(labels.indexOf("sepal_width"));
    expect(chart.querySelectorAll("circle")).toHaveLength(8); // 2 samples x 4 features
  });
});

describe("week 10 hyper-parameter heatmap", () => {
  it("shows validation scores, highlights the best cell, and toggles to train scores", async () => {
    render(<HyperparamHeatmapViz />);
    fireEvent.click(screen.getByRole("button", { name: "執行格點搜尋" }));

    const table = await screen.findByRole("table", { name: "驗證準確率熱力圖" });
    expect(within(table).getByText("90.0").className).toContain("ring-amber-500");
    expect(screen.getByText(/驗證準確率/)).toHaveTextContent("90.0%");

    fireEvent.click(screen.getByRole("radio", { name: "訓練分數" }));
    const trainTable = screen.getByRole("table", { name: "訓練準確率熱力圖" });
    expect(within(trainTable).getByText("100.0")).toBeInTheDocument();
  });
});
