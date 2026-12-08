import { afterEach, describe, it, expect, vi } from "vitest";
import { render, screen, waitFor, fireEvent } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import SurveyPage from "../SurveyPage";
import { fetchAPI } from "../../lib/api";

const { survey } = vi.hoisted(() => ({
  survey: {
    survey_id: "MLDL-SAT-001",
    semester: "115-1",
    phases: [
      { key: "midterm", label: "期中", submitted: false },
      { key: "final", label: "期末", submitted: false },
    ],
    scale: { min: 1, max: 5, labels: ["非常不同意", "不同意", "普通", "同意", "非常同意"] },
    items: [
      { id: "CC-1", section: "CC", section_label: "課程內容", text: "組織清楚", text_en: "", type: "likert" },
      { id: "AI-1", section: "AI", section_label: "AI 助教", text: "回答有用", text_en: "", type: "likert" },
      { id: "OQ-1", section: "OQ", section_label: "開放性問題", text: "印象最深", text_en: "", type: "open" },
    ],
    can_submit: true,
  },
}));

vi.mock("../../lib/api", async (importOriginal) => {
  const mod = await importOriginal<typeof import("../../lib/api")>();
  return {
    ...mod,
    fetchAPI: vi.fn((_path: string, body?: unknown) =>
      Promise.resolve(body ? { ok: true } : survey)),
  };
});
vi.mock("../../hooks/useAuth", () => ({
  useAuth: () => ({ token: "t", user: { role: "student" } }),
}));

const renderPage = () => render(<MemoryRouter><SurveyPage /></MemoryRouter>);

describe("SurveyPage", () => {
  afterEach(() => vi.mocked(fetchAPI).mockClear());

  it("blocks submission until every Likert item is answered", async () => {
    renderPage();
    await screen.findByText("組織清楚");
    const [firstGroup] = screen.getAllByRole("radiogroup");
    fireEvent.click(firstGroup.querySelectorAll<HTMLInputElement>('input[type="radio"]')[3]); // answer only CC-1
    fireEvent.click(screen.getByRole("button", { name: "送出問卷" }));

    expect(await screen.findByRole("alert")).toHaveTextContent("完成所有量表題");
    expect(vi.mocked(fetchAPI)).toHaveBeenCalledTimes(1); // only the initial GET
  });

  it("submits all answers with the selected phase", async () => {
    renderPage();
    await screen.findByText("組織清楚");
    for (const group of screen.getAllByRole("radiogroup")) {
      fireEvent.click(group.querySelectorAll<HTMLInputElement>('input[type="radio"]')[4]);
    }
    fireEvent.change(screen.getByLabelText("OQ-1"), { target: { value: "梯度下降動畫" } });
    fireEvent.click(screen.getByRole("button", { name: "送出問卷" }));

    await waitFor(() => expect(screen.getByText(/感謝填答/)).toBeInTheDocument());
    expect(vi.mocked(fetchAPI)).toHaveBeenLastCalledWith(
      "/api/survey",
      { phase: "midterm", likert: { "CC-1": 5, "AI-1": 5 }, open: { "OQ-1": "梯度下降動畫" } },
      "t",
    );
  });
});
