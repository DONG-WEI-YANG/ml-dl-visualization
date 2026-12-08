import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { APIError, fetchAPI } from "../lib/api";
import { useAuth } from "../hooks/useAuth";

export interface SurveyItem {
  id: string;
  section: "CC" | "PX" | "AI" | "OQ";
  section_label: string;
  text: string;
  text_en: string;
  type: "likert" | "open";
}

interface SurveyState {
  survey_id: string;
  semester: string;
  phases: { key: "midterm" | "final"; label: string; submitted: boolean }[];
  scale: { min: number; max: number; labels: string[] };
  items: SurveyItem[];
  can_submit: boolean;
}

export default function SurveyPage() {
  const { token } = useAuth();
  const [survey, setSurvey] = useState<SurveyState | null>(null);
  const [phase, setPhase] = useState<"midterm" | "final" | "">("");
  const [likert, setLikert] = useState<Record<string, number>>({});
  const [openAnswers, setOpenAnswers] = useState<Record<string, string>>({});
  const [error, setError] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [done, setDone] = useState(false);

  useEffect(() => {
    fetchAPI<SurveyState>("/api/survey", undefined, token ?? undefined)
      .then((data) => {
        setSurvey(data);
        const open = data.phases.find((p) => !p.submitted);
        setPhase(open ? open.key : "");
      })
      .catch(() => setError("無法載入問卷，請稍後再試"));
  }, [token]);

  const sections = useMemo(() => {
    const groups: { label: string; items: SurveyItem[] }[] = [];
    for (const item of survey?.items ?? []) {
      const last = groups[groups.length - 1];
      if (last && last.label === item.section_label) last.items.push(item);
      else groups.push({ label: item.section_label, items: [item] });
    }
    return groups;
  }, [survey]);

  if (error && !survey) return <p className="p-8 text-red-600">{error}</p>;
  if (!survey) return <p className="p-8 text-gray-400">載入中...</p>;

  const likertItems = survey.items.filter((it) => it.type === "likert");
  const answered = likertItems.filter((it) => likert[it.id]).length;
  const available = survey.phases.filter((p) => !p.submitted);

  if (!survey.can_submit) {
    return (
      <div className="max-w-3xl mx-auto p-8 space-y-3">
        <h1 className="text-2xl font-bold text-gray-900">平台滿意度問卷</h1>
        <p className="text-gray-600">問卷由學生填寫；教師與管理員可在<Link to="/dashboard" className="text-blue-600 underline">學習分析儀表板</Link>查看匿名彙整結果。</p>
      </div>
    );
  }

  if (done || available.length === 0) {
    return (
      <div className="max-w-3xl mx-auto p-8 space-y-3">
        <h1 className="text-2xl font-bold text-gray-900">平台滿意度問卷</h1>
        <p className="text-green-700">{done ? "感謝填答！您的回覆已匿名送出。" : "本學期的問卷您都已填寫完成，謝謝！"}</p>
      </div>
    );
  }

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!phase || answered < likertItems.length) {
      setError("請選擇施測階段並完成所有量表題");
      return;
    }
    setSubmitting(true);
    setError("");
    try {
      await fetchAPI("/api/survey", { phase, likert, open: openAnswers }, token ?? undefined);
      setDone(true);
    } catch (err) {
      setError(err instanceof APIError && err.detail ? err.detail : "送出失敗，請稍後再試");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <form onSubmit={submit} className="max-w-3xl mx-auto p-6 space-y-6">
      <header className="space-y-1">
        <h1 className="text-2xl font-bold text-gray-900">平台滿意度問卷</h1>
        <p className="text-sm text-gray-500">
          問卷編號 {survey.survey_id}・匿名填答，教師只會看到全班彙整統計・約 10 分鐘
        </p>
      </header>

      <fieldset className="border rounded-xl p-4">
        <legend className="px-1 text-sm font-medium text-gray-700">施測階段</legend>
        <div className="flex flex-wrap gap-4">
          {survey.phases.map((p) => (
            <label key={p.key} className={`flex items-center gap-2 text-sm ${p.submitted ? "text-gray-400" : ""}`}>
              <input type="radio" name="phase" value={p.key} disabled={p.submitted}
                checked={phase === p.key} onChange={() => setPhase(p.key)} />
              {p.label}{p.submitted && "（已填）"}
            </label>
          ))}
        </div>
      </fieldset>

      {sections.map((sec) => (
        <section key={sec.label} className="border rounded-xl p-4 space-y-4">
          <h2 className="text-lg font-semibold text-gray-900">{sec.label}</h2>
          {sec.items.map((it) => (
            <div key={it.id} className="space-y-2">
              <p className="text-sm text-gray-800"><span className="font-mono text-gray-400 mr-2">{it.id}</span>{it.text}</p>
              {it.type === "likert" ? (
                <div role="radiogroup" aria-label={it.id} className="grid grid-cols-5 gap-1">
                  {survey.scale.labels.map((label, idx) => {
                    const value = idx + 1;
                    const checked = likert[it.id] === value;
                    return (
                      <label key={value}
                        className={`flex flex-col items-center gap-1 rounded-lg border px-1 py-2 text-xs cursor-pointer ${checked ? "border-blue-500 bg-blue-50 text-blue-700" : "border-gray-200 text-gray-600"}`}>
                        <input type="radio" className="sr-only" name={it.id} value={value} checked={checked}
                          onChange={() => setLikert((prev) => ({ ...prev, [it.id]: value }))} />
                        <span className="text-base font-semibold">{value}</span>
                        <span className="text-center leading-tight">{label}</span>
                      </label>
                    );
                  })}
                </div>
              ) : (
                <textarea aria-label={it.id} maxLength={1000} rows={3}
                  className="w-full border rounded-lg p-2 text-sm" placeholder="選填"
                  value={openAnswers[it.id] ?? ""}
                  onChange={(e) => setOpenAnswers((prev) => ({ ...prev, [it.id]: e.target.value }))} />
              )}
            </div>
          ))}
        </section>
      ))}

      {error && <p role="alert" className="text-sm text-red-600">{error}</p>}
      <div className="flex items-center justify-between">
        <span className="text-sm text-gray-500">量表題已完成 {answered} / {likertItems.length}</span>
        <button type="submit" disabled={submitting}
          className="bg-blue-600 text-white rounded-lg px-5 py-2 disabled:opacity-50">
          {submitting ? "送出中..." : "送出問卷"}
        </button>
      </div>
    </form>
  );
}
