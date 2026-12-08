export interface ShapResult {
  feature_names: string[];
  target_class: number;
  base_value: number;
  shap_values: number[][];
  feature_values: number[][]; // min-max scaled to 0..1 for colour
  mean_abs_shap: number[];
}

const W = 640;
const ROW_H = 46;
const LEFT = 110;
const RIGHT = 16;
const TOP = 10;
const AXIS_H = 34;
const DOT_R = 3.2;

/** Blue (low feature value) -> red (high), the usual SHAP colour convention. */
function valueColor(t: number) {
  const r = Math.round(37 + (220 - 37) * t);
  const g = Math.round(99 + (38 - 99) * t);
  const b = Math.round(235 + (38 - 235) * t);
  return `rgb(${r},${g},${b})`;
}

/** Stack dots that land in the same x-bin upward/downward so they don't overlap. */
function swarmOffsets(xs: number[], binPx: number) {
  const counts = new Map<number, number>();
  return xs.map((x) => {
    const bin = Math.round(x / binPx);
    const k = counts.get(bin) ?? 0;
    counts.set(bin, k + 1);
    const step = Math.ceil(k / 2) * DOT_R * 1.6;
    return k % 2 === 0 ? step : -step;
  });
}

export default function ShapBeeswarm({ data, classLabel }: { data: ShapResult; classLabel: string }) {
  const order = data.feature_names
    .map((_, j) => j)
    .sort((a, b) => data.mean_abs_shap[b] - data.mean_abs_shap[a]);
  const all = data.shap_values.flat();
  const maxAbs = Math.max(1e-6, ...all.map(Math.abs));
  const plotW = W - LEFT - RIGHT;
  const xOf = (v: number) => LEFT + ((v + maxAbs) / (2 * maxAbs)) * plotW;
  const H = TOP + order.length * ROW_H + AXIS_H;
  const ticks = [-maxAbs, -maxAbs / 2, 0, maxAbs / 2, maxAbs];

  return (
    <figure className="space-y-2">
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto" role="img"
        aria-label={`SHAP 蜂群圖：各特徵對預測為「${classLabel}」機率的影響`}>
        <line x1={xOf(0)} x2={xOf(0)} y1={TOP} y2={TOP + order.length * ROW_H} stroke="var(--color-gray-400)" />
        {order.map((j, row) => {
          const cy = TOP + row * ROW_H + ROW_H / 2;
          const xs = data.shap_values.map((r) => xOf(r[j]));
          const offsets = swarmOffsets(xs, DOT_R * 1.4);
          return (
            <g key={data.feature_names[j]}>
              <line x1={LEFT} x2={W - RIGHT} y1={cy} y2={cy} stroke="var(--color-gray-200)" />
              <text x={LEFT - 8} y={cy + 4} textAnchor="end" fontSize="12" fill="var(--color-gray-700)">
                {data.feature_names[j]}
              </text>
              {xs.map((x, i) => (
                <circle key={i} cx={x} cy={cy + Math.max(-ROW_H / 2 + 4, Math.min(ROW_H / 2 - 4, offsets[i]))}
                  r={DOT_R} fill={valueColor(data.feature_values[i][j])} fillOpacity={0.85}>
                  <title>{`${data.feature_names[j]}：SHAP ${data.shap_values[i][j].toFixed(3)}`}</title>
                </circle>
              ))}
            </g>
          );
        })}
        {ticks.map((t) => (
          <g key={t}>
            <line x1={xOf(t)} x2={xOf(t)} y1={TOP + order.length * ROW_H} y2={TOP + order.length * ROW_H + 4} stroke="var(--color-gray-500)" />
            <text x={xOf(t)} y={TOP + order.length * ROW_H + 16} textAnchor="middle" fontSize="10" fill="var(--color-gray-500)">
              {t.toFixed(2)}
            </text>
          </g>
        ))}
        <text x={LEFT + plotW / 2} y={H - 4} textAnchor="middle" fontSize="11" fill="var(--color-gray-600)">
          SHAP 值（對「{classLabel}」機率的影響，正值＝推高）
        </text>
      </svg>
      <figcaption className="flex flex-wrap items-center gap-3 text-xs text-gray-500">
        <span className="flex items-center gap-1">
          特徵值
          <span className="inline-block w-24 h-2 rounded"
            style={{ background: `linear-gradient(to right, ${valueColor(0)}, ${valueColor(1)})` }} />
          低 → 高
        </span>
        <span>基準機率 {(data.base_value * 100).toFixed(1)}%；每一點是一個樣本，依平均 |SHAP| 由上到下排序。</span>
      </figcaption>
    </figure>
  );
}
