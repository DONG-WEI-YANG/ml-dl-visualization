import { useEffect, useState } from "react";
import { downloadWithAuth, fetchAPI } from "../../lib/api";
import type { SurveyItem } from "../../pages/SurveyPage";

interface ItemStat extends SurveyItem {
  n: number;
  mean?: number | null;
  sd?: number | null;
  distribution?: number[];
  responses?: string[];
}

interface Summary {
  respondents: number;
  enrolled: number;
  response_rate: number | null;
  min_group_size: number;
  suppressed: boolean;
  withheld_groups: number;
  sections: { section: string; label: string; mean: number | null }[];
  items: ItemStat[];
}

interface Props {
  token: string | null;
  semester: string;
  className: string;
}

const TOOLS = [
  { key: "concept-quiz-template", label: "概念理解測驗模板" },
  { key: "project-rubric", label: "期末專題評分表" },
  { key: "satisfaction-survey", label: "平台使用滿意度問卷" },
];

export function AssessmentToolsCard({ token }: { token: string | null }) {
  const [error, setError] = useState("");
  return (
    <section className="border border-gray-200 rounded-xl p-6">
      <h2 className="text-lg font-semibold text-gray-900 mb-1">評量工具集</h2>
      <p className="text-sm text-gray-500 mb-3">下載可列印的 HTML 版本（含答案與評分規準，僅限教師）。各週評量規準可於每週頁面「本週教材」下載。</p>
      <div className="flex flex-wrap gap-2">
        {TOOLS.map((t) => (
          <button key={t.key} type="button"
            onClick={() => {
              setError("");
              downloadWithAuth(`/api/curriculum/assessment/${t.key}`, token, `${t.key}.html`)
                .catch(() => setError(`${t.label}下載失敗`));
            }}
            className="px-3 py-2 border border-gray-200 rounded-lg text-sm text-gray-700 hover:bg-gray-50">
            📋 {t.label}
          </button>
        ))}
      </div>
      {error && <p role="alert" className="mt-2 text-xs text-red-600">{error}</p>}
    </section>
  );
}

export default function SurveySummaryPanel({ token, semester, className }: Props) {
  const [phase, setPhase] = useState<"" | "midterm" | "final">("");
  const [data, setData] = useState<Summary | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    let cancelled = false;
    const params = new URLSearchParams();
    if (semester) params.set("semester", semester);
    if (className) params.set("class_name", className);
    if (phase) params.set("phase", phase);
    const qs = params.size ? `?${params}` : "";
    fetchAPI<Summary>(`/api/survey/summary${qs}`, undefined, token ?? undefined)
      .then((d) => { if (!cancelled) { setData(d); setError(""); } })
      .catch(() => { if (!cancelled) { setData(null); setError("無法載入問卷統計"); } });
    return () => { cancelled = true; };
  }, [token, semester, className, phase]);

  const likert = data?.items.filter((it) => it.type === "likert") ?? [];
  const open = data?.items.filter((it) => it.type === "open") ?? [];

  return (
    <section className="border border-gray-200 rounded-xl p-6 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-lg font-semibold text-gray-900">滿意度問卷統計（匿名）</h2>
        <select aria-label="問卷階段" value={phase} onChange={(e) => setPhase(e.target.value as typeof phase)}
          className="border rounded px-2 py-1 text-sm">
          <option value="">全部階段</option>
          <option value="midterm">期中</option>
          <option value="final">期末</option>
        </select>
      </div>
      {error && <p className="text-sm text-red-600">{error}</p>}
      {data && (
        <>
          <p className="text-sm text-gray-600">
            納入統計 {data.respondents} 人
            {data.response_rate != null && `／應填 ${data.enrolled} 人，填答率 ${(data.response_rate * 100).toFixed(1)}%`}
            {data.response_rate == null && data.withheld_groups === 0 && "（選擇階段後顯示填答率）"}
          </p>
          {data.withheld_groups > 0 && (
            <p className="text-sm text-amber-700">
              為保護匿名性，填答未滿 {data.min_group_size} 人的班級／階段（{data.withheld_groups} 組）不納入統計。
            </p>
          )}
          {data.suppressed ? null : data.respondents === 0 ? (
            <p className="text-sm text-gray-400">尚無填答資料。學生可從側邊欄「滿意度問卷」填寫。</p>
          ) : (
            <>
              <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                {data.sections.map((s) => (
                  <div key={s.section} className="border rounded-lg p-3">
                    <p className="text-sm text-gray-500">{s.label}</p>
                    <p className="text-2xl font-bold text-blue-600">{s.mean ?? "—"}<span className="text-sm text-gray-400"> / 5</span></p>
                  </div>
                ))}
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-sm text-left">
                  <thead><tr className="text-gray-500">
                    <th className="p-2">題號</th><th className="p-2">題目</th><th className="p-2">n</th>
                    <th className="p-2">平均</th><th className="p-2">標準差</th><th className="p-2">1–5 分人數</th>
                  </tr></thead>
                  <tbody>{likert.map((it) => (
                    <tr key={it.id} className="border-t">
                      <td className="p-2 font-mono text-gray-400">{it.id}</td>
                      <td className="p-2">{it.text}</td>
                      <td className="p-2">{it.n}</td>
                      <td className="p-2 font-semibold">{it.mean ?? "—"}</td>
                      <td className="p-2">{it.sd ?? "—"}</td>
                      <td className="p-2 whitespace-nowrap text-gray-500">{it.distribution?.join(" / ")}</td>
                    </tr>
                  ))}</tbody>
                </table>
              </div>
              {open.map((it) => it.responses && it.responses.length > 0 && (
                <details key={it.id} className="border rounded-lg p-3">
                  <summary className="cursor-pointer text-sm font-medium">{it.id} {it.text}（{it.n} 則）</summary>
                  <ul className="mt-2 space-y-1 text-sm text-gray-700 list-disc pl-5">
                    {it.responses.map((r, i) => <li key={i}>{r}</li>)}
                  </ul>
                </details>
              ))}
            </>
          )}
        </>
      )}
    </section>
  );
}
