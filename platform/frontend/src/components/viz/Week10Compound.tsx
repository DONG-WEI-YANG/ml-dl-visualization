import LearningCurveViz from "./LearningCurveViz";
import HyperparamHeatmapViz from "./HyperparamHeatmapViz";

/** Week 10: learning curves (diagnose over/under-fitting) + grid search (tune it). */
export default function Week10Compound() {
  return (
    <div className="space-y-8">
      <LearningCurveViz />
      <div className="border-t border-gray-100 pt-6">
        <HyperparamHeatmapViz />
      </div>
    </div>
  );
}
