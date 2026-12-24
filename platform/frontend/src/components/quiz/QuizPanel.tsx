import { useState, useEffect, useCallback } from "react";
import { fetchAPI } from "../../lib/api";
import { useAuth } from "../../hooks/useAuth";

type Answer = number | number[];

interface Question {
  id: string;
  question: string;
  options: string[];
  question_type?: "single" | "multiple";
  category: string;
}

interface GradeResult {
  score: number;
  total: number;
  percentage: number;
  results: { id: string; correct: boolean; correct_answer: Answer; user_answer: Answer | null; explanation: string }[];
}

const CATEGORIES: Record<string, { label: string; badge: string }> = {
  concept: { label: "概念", badge: "bg-blue-100 text-blue-600" },
  application: { label: "應用", badge: "bg-green-100 text-green-600" },
  genai: { label: "生成式AI", badge: "bg-amber-100 text-amber-700" },
};
const DEFAULT_CATEGORY = { label: "程式", badge: "bg-purple-100 text-purple-600" };
const categoryOf = (category: string) => CATEGORIES[category] ?? DEFAULT_CATEGORY;

const includesOption = (answer: Answer | null | undefined, index: number) =>
  Array.isArray(answer) ? answer.includes(index) : answer === index;

export default function QuizPanel({ week }: { week: number }) {
  const { token } = useAuth();
  const [questions, setQuestions] = useState<Question[]>([]);
  const [answers, setAnswers] = useState<Record<string, Answer>>({});
  const [result, setResult] = useState<GradeResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<"load" | "submit" | null>(null);

  const loadQuestions = useCallback(() => {
    setError(null);
    fetchAPI<{ questions: Question[] }>(`/api/quiz/week/${week}`)
      .then((data) => {
        setQuestions(data.questions);
        setAnswers({});
        setResult(null);
      })
      .catch(() => {
        setQuestions([]);
        setError("load");
      });
  }, [week]);

  useEffect(() => {
    loadQuestions();
  }, [loadQuestions]);

  const submit = async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await fetchAPI<GradeResult>("/api/quiz/submit", { week, answers }, token ?? undefined);
      setResult(data);
    } catch {
      setError("submit");
    }
    setLoading(false);
  };

  const selectOption = (q: Question, index: number) => {
    setAnswers((prev) => {
      if (q.question_type !== "multiple") return { ...prev, [q.id]: index };
      const current = prev[q.id];
      const chosen = Array.isArray(current) ? current : [];
      const next = chosen.includes(index) ? chosen.filter((i) => i !== index) : [...chosen, index].sort((a, b) => a - b);
      // Clearing every option makes the question unanswered again.
      const updated = { ...prev, [q.id]: next };
      if (next.length === 0) delete updated[q.id];
      return updated;
    });
  };

  const reset = () => {
    setAnswers({});
    setResult(null);
  };

  const getCategorySummary = () => {
    if (!result) return null;
    const categoryStats: Record<string, { correct: number; total: number }> = {};
    for (const r of result.results) {
      const q = questions.find((qq) => qq.id === r.id);
      const cat = q?.category || "other";
      if (!categoryStats[cat]) categoryStats[cat] = { correct: 0, total: 0 };
      categoryStats[cat].total++;
      if (r.correct) categoryStats[cat].correct++;
    }
    return categoryStats;
  };

  if (questions.length === 0) {
    if (!error) return null;
    return (
      <div className="border border-amber-200 bg-amber-50 rounded-xl p-5" role="alert">
        <p className="text-sm font-medium text-amber-800">無法載入測驗，請檢查連線後重試。</p>
        <button
          type="button"
          onClick={loadQuestions}
          className="mt-3 px-3 py-1.5 rounded-lg bg-amber-700 text-white text-sm focus:outline-none focus:ring-2 focus:ring-amber-500"
        >
          重新載入測驗
        </button>
      </div>
    );
  }

  const categorySummary = getCategorySummary();

  return (
    <div className="border border-gray-200 rounded-xl p-6" role="region" aria-label="Weekly quiz">
      <div className="flex items-center justify-between mb-4">
        <h2 className="text-lg font-semibold text-gray-900">即時測驗</h2>
        {result && (
          <span className={`text-sm font-bold px-3 py-1 rounded-full ${
            result.percentage >= 80 ? "bg-green-100 text-green-700" :
            result.percentage >= 60 ? "bg-yellow-100 text-yellow-700" :
            "bg-red-100 text-red-700"
          }`}>
            {result.score}/{result.total} ({result.percentage}%)
          </span>
        )}
      </div>

      {error === "submit" && (
        <p role="alert" className="mb-4 rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-700">
          批改失敗，答案已保留，請稍後再試。
        </p>
      )}

      {questions.some((q) => q.question_type === "multiple") && (
        <p className="mb-3 text-xs text-gray-500">標示「多選」的題目有兩個以上正確答案，須全部選對才計分。</p>
      )}

      <div className="space-y-4">
        {questions.map((q, qi) => {
          const qResult = result?.results.find((r) => r.id === q.id);
          const multiple = q.question_type === "multiple";
          return (
            <div key={q.id} className={`p-3 rounded-lg ${
              qResult ? (qResult.correct ? "bg-green-50" : "bg-red-50") : "bg-gray-50"
            }`}>
              <p className="text-sm font-medium mb-2 flex items-center gap-2">
                <span>{qi + 1}. {q.question}</span>
                <span className={`shrink-0 text-[10px] px-1.5 py-0.5 rounded ${categoryOf(q.category).badge}`}>
                  {categoryOf(q.category).label}
                </span>
                {multiple && (
                  <span className="shrink-0 text-[10px] px-1.5 py-0.5 rounded bg-rose-100 text-rose-700">多選</span>
                )}
              </p>
              <div className="space-y-1" role={multiple ? "group" : "radiogroup"} aria-label={`Question ${qi + 1} options`}>
                {q.options.map((opt, oi) => {
                  const selected = includesOption(answers[q.id], oi);
                  const isCorrect = includesOption(qResult?.correct_answer, oi);
                  const isWrong = !!qResult && !isCorrect && includesOption(qResult.user_answer, oi);
                  const isMissed = multiple && !!qResult && isCorrect && !includesOption(qResult.user_answer, oi);

                  return (
                    <button
                      key={oi}
                      role={multiple ? "checkbox" : "radio"}
                      aria-checked={selected}
                      disabled={!!result}
                      onClick={() => selectOption(q, oi)}
                      className={`w-full text-left px-3 py-2 rounded text-sm border transition ${
                        result
                          ? isCorrect
                            ? "border-green-400 bg-green-100 text-green-800"
                            : isWrong
                            ? "border-red-400 bg-red-100 text-red-800"
                            : "border-gray-200 text-gray-500"
                          : selected
                          ? "border-blue-400 bg-blue-50 text-blue-700"
                          : "border-gray-200 hover:border-gray-300"
                      }`}
                    >
                      {multiple && (
                        <span aria-hidden="true" className="mr-2 inline-flex h-4 w-4 items-center justify-center rounded-sm border border-current align-text-bottom text-xs leading-none">
                          {selected ? "✓" : ""}
                        </span>
                      )}
                      <span className="font-mono mr-2">{String.fromCharCode(65 + oi)}.</span>
                      {opt}
                      {isMissed && <span className="ml-2 text-xs font-medium">（漏選）</span>}
                    </button>
                  );
                })}
              </div>
              {qResult && !qResult.correct && qResult.explanation && (
                <p className="mt-2 text-xs text-blue-700 bg-blue-50 border border-blue-200 rounded px-3 py-2">
                  💡 {qResult.explanation}
                </p>
              )}
            </div>
          );
        })}
      </div>

      {result && categorySummary && (
        <div className="mt-4 p-3 bg-gray-50 rounded-lg">
          <p className="text-xs font-semibold text-gray-700 mb-2">各類別表現</p>
          <div className="flex flex-wrap gap-2">
            {Object.entries(categorySummary).map(([cat, stats]) => {
              const pct = Math.round((stats.correct / stats.total) * 100);
              const isStrong = pct >= 80;
              const isWeak = pct < 60;
              return (
                <span
                  key={cat}
                  className={`text-xs px-2 py-1 rounded-full font-medium ${
                    isStrong
                      ? "bg-green-100 text-green-700"
                      : isWeak
                      ? "bg-red-100 text-red-700"
                      : "bg-yellow-100 text-yellow-700"
                  }`}
                >
                  {categoryOf(cat).label} {stats.correct}/{stats.total}
                  {isStrong ? " ✓" : isWeak ? " ✗" : ""}
                </span>
              );
            })}
          </div>
          <p className="text-[10px] text-gray-400 mt-1.5">
            ✓ 表現優良（≥80%） ✗ 需加強（&lt;60%）
          </p>
        </div>
      )}

      <div className="flex gap-2 mt-4">
        {!result ? (
          <button
            onClick={submit}
            disabled={loading || Object.keys(answers).length < questions.length}
            className="px-4 py-2 bg-blue-500 text-white rounded-lg text-sm font-medium hover:bg-blue-600 disabled:opacity-50"
          >
            {loading ? "批改中..." : "提交答案"}
          </button>
        ) : (
          <button
            onClick={reset}
            className="px-4 py-2 bg-gray-500 text-white rounded-lg text-sm font-medium hover:bg-gray-600"
          >
            重新作答
          </button>
        )}
        <span className="text-xs text-gray-400 self-center">
          {!result && `已作答 ${Object.keys(answers).length}/${questions.length}`}
        </span>
      </div>
    </div>
  );
}
