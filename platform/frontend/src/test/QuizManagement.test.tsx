import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import QuizManagement from "../pages/QuizManagement";

const auth = { user: { role: "admin" }, token: "t", logout: vi.fn() };
vi.mock("../hooks/useAuth", () => ({ useAuth: () => auth }));

const QUESTION = {
  id: "curriculum-w11-q11", week: 11, question: "哪些是生成模型？",
  options: ["GAN", "K-means", "VAE"], answer: [0, 2], explanation: "", category: "genai",
};
const fetchMock = vi.fn();

describe("QuizManagement multiple choice", () => {
  beforeEach(() => {
    fetchMock.mockReset();
    fetchMock.mockImplementation(async () => new Response(JSON.stringify({ questions: [QUESTION] }), { status: 200 }));
    vi.stubGlobal("fetch", fetchMock);
  });
  afterEach(() => vi.unstubAllGlobals());

  const putBody = () => {
    const call = fetchMock.mock.calls.find(([, init]) => init?.method === "PUT");
    return call && JSON.parse(call[1].body);
  };

  it("lists all correct answers and saves an edited answer set", async () => {
    render(<QuizManagement />);
    expect(await screen.findByText("A. GAN、C. VAE")).toBeInTheDocument();
    fireEvent.click(screen.getByText("編輯"));
    fireEvent.click(screen.getByRole("checkbox", { name: "選項 B 為正確答案" }));
    fireEvent.click(screen.getByText("儲存"));
    await waitFor(() => expect(putBody()?.answer).toEqual([0, 1, 2]));
  });

  it("rejects a multiple-choice question with one answer and can switch to single", async () => {
    render(<QuizManagement />);
    fireEvent.click(await screen.findByText("編輯"));
    fireEvent.click(screen.getByRole("checkbox", { name: "選項 A 為正確答案" }));
    fireEvent.click(screen.getByText("儲存"));
    expect(await screen.findByText("多選題至少需要 2 個正確答案")).toBeInTheDocument();
    expect(putBody()).toBeUndefined();
    fireEvent.click(screen.getByRole("checkbox", { name: "多選題" }));
    fireEvent.click(screen.getByText("儲存"));
    await waitFor(() => expect(putBody()?.answer).toBe(2));
  });
});
