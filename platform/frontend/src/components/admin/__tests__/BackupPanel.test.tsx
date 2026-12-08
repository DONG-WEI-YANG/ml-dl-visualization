import { afterEach, describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";
import BackupPanel from "../BackupPanel";
import { fetchAPI } from "../../../lib/api";

const { state } = vi.hoisted(() => ({
  state: {
    snapshots: [{ name: "app-20261208-030000-auto.db", kind: "auto", taken_at: "2026-12-08T03:00:00+08:00", size_bytes: 2_621_440 }],
  },
}));

vi.mock("../../../lib/api", async (importOriginal) => {
  const mod = await importOriginal<typeof import("../../../lib/api")>();
  return {
    ...mod,
    fetchAPI: vi.fn((_path: string, body?: unknown) => {
      if (body) {
        const snap = { name: "app-20261208-180000-manual.db", kind: "manual", taken_at: "2026-12-08T18:00:00+08:00", size_bytes: 2_700_000 };
        state.snapshots = [snap, ...state.snapshots];
        return Promise.resolve(snap);
      }
      return Promise.resolve({
        auto_enabled: true, directory: "/data/backups",
        retention: { daily: 14, weekly: 8, manual: 10 },
        snapshots: state.snapshots,
      });
    }),
  };
});

afterEach(() => vi.mocked(fetchAPI).mockClear());

describe("BackupPanel", () => {
  it("shows the latest snapshot and retention policy", async () => {
    render(<BackupPanel token="t" />);
    expect(await screen.findByText("2026-12-08 03:00", { selector: "strong" })).toBeInTheDocument();
    expect(screen.getByText(/保留最近 14 天每日一份＋8 週每週一份/)).toBeInTheDocument();
  });

  it("creates a manual backup and refreshes the list", async () => {
    render(<BackupPanel token="t" />);
    await screen.findByText("2026-12-08 03:00", { selector: "strong" });
    fireEvent.click(screen.getByRole("button", { name: "立即備份" }));
    expect(await screen.findByRole("status")).toHaveTextContent("app-20261208-180000-manual.db（2.6 MB）");
    expect(vi.mocked(fetchAPI)).toHaveBeenCalledWith("/api/admin/backups", {}, "t");
    expect(await screen.findByText("2026-12-08 18:00", { selector: "strong" })).toBeInTheDocument();
  });
});
