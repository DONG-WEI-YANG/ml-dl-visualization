import { useCallback, useEffect, useState } from "react";
import { fetchAPI } from "../../lib/api";

interface Snapshot {
  name: string;
  kind: "auto" | "manual";
  taken_at: string;
  size_bytes: number;
}

interface BackupStatus {
  auto_enabled: boolean;
  directory: string;
  retention: { daily: number; weekly: number; manual: number };
  snapshots: Snapshot[];
}

const fmtSize = (b: number) => (b >= 1048576 ? `${(b / 1048576).toFixed(1)} MB` : `${(b / 1024).toFixed(0)} KB`);
const fmtTime = (iso: string) => iso.replace("T", " ").slice(0, 16);

export default function BackupPanel({ token }: { token: string | null }) {
  const [status, setStatus] = useState<BackupStatus | null>(null);
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<{ text: string; err?: boolean } | null>(null);

  const load = useCallback(() => {
    fetchAPI<BackupStatus>("/api/admin/backups", undefined, token ?? undefined)
      .then(setStatus)
      .catch(() => setMsg({ text: "無法讀取備份狀態", err: true }));
  }, [token]);

  useEffect(() => { load(); }, [load]);

  const backupNow = async () => {
    setBusy(true);
    setMsg(null);
    try {
      const snap = await fetchAPI<Snapshot>("/api/admin/backups", {}, token ?? undefined);
      setMsg({ text: `已建立備份 ${snap.name}（${fmtSize(snap.size_bytes)}）` });
      load();
    } catch {
      setMsg({ text: "備份失敗，請查看伺服器紀錄", err: true });
    }
    setBusy(false);
  };

  const latest = status?.snapshots[0];

  return (
    <section className="border border-gray-200 rounded-xl p-6 space-y-4" aria-labelledby="backup-title">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 id="backup-title" className="text-lg font-semibold text-gray-900">資料庫備份</h2>
          <p className="mt-1 text-xs text-gray-500">
            {status?.auto_enabled
              ? `每日自動備份（台北時間），保留最近 ${status.retention.daily} 天每日一份＋${status.retention.weekly} 週每週一份；手動備份保留最近 ${status.retention.manual} 份。`
              : "自動備份未啟用（僅正式環境啟用），仍可手動備份。"}
            備份含個資與密碼雜湊，只存於私人 bucket，不提供網頁下載。
          </p>
        </div>
        <button type="button" onClick={backupNow} disabled={busy}
          className="px-4 py-2 bg-slate-700 text-white text-sm rounded-lg hover:bg-slate-800 disabled:opacity-50">
          {busy ? "備份中…" : "立即備份"}
        </button>
      </div>

      {msg && <p role={msg.err ? "alert" : "status"} className={`text-sm ${msg.err ? "text-red-600" : "text-green-600"}`}>{msg.text}</p>}

      {status && (
        <>
          <p className="text-sm text-gray-700">
            {latest ? <>最近一次：<strong>{fmtTime(latest.taken_at)}</strong>（{latest.kind === "auto" ? "自動" : "手動"}）· 共 {status.snapshots.length} 份</> : "尚無備份"}
            <span className="ml-2 text-xs text-gray-400 break-all">{status.directory}</span>
          </p>
          {status.snapshots.length > 0 && (
            <details className="text-sm">
              <summary className="cursor-pointer text-gray-600">查看全部備份</summary>
              <table className="mt-2 w-full text-left text-xs">
                <thead><tr className="text-gray-500"><th className="py-1">時間</th><th>類型</th><th>大小</th><th>檔名</th></tr></thead>
                <tbody>
                  {status.snapshots.map((s) => (
                    <tr key={s.name} className="border-t border-gray-100">
                      <td className="py-1">{fmtTime(s.taken_at)}</td>
                      <td>{s.kind === "auto" ? "自動" : "手動"}</td>
                      <td>{fmtSize(s.size_bytes)}</td>
                      <td className="font-mono text-gray-500">{s.name}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </details>
          )}
        </>
      )}
    </section>
  );
}
