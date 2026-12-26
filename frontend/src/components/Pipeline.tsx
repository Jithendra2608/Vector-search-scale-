import type { PipelineStep } from "@/services/api";

export default function Pipeline({
  title,
  steps,
}: {
  title: string;
  steps: PipelineStep[];
}) {
  return (
    <section className="card p-5" aria-live="polite">
      <div className="flex items-center justify-between gap-3 mb-4">
        <h2 className="font-semibold text-ink">{title}</h2>
        <span className="text-xs text-ink-soft">Live steps</span>
      </div>
      <ol className="space-y-3">
        {steps.map((step, index) => {
          const tone =
            step.status === "done"
              ? "bg-teal text-white"
              : step.status === "active"
                ? "bg-coral text-white animate-pulse"
                : step.status === "error"
                  ? "bg-coral text-white"
                  : "bg-mist text-ink-soft";
          return (
            <li key={step.id} className="flex gap-3">
              <div
                className={`mt-0.5 h-7 w-7 shrink-0 rounded-full text-xs font-bold flex items-center justify-center ${tone}`}
              >
                {step.status === "done" ? "✓" : index + 1}
              </div>
              <div>
                <p className="text-sm font-medium text-ink">{step.title}</p>
                <p className="text-xs text-ink-soft leading-relaxed">
                  {step.detail}
                  {typeof step.duration_ms === "number" ? ` · ${step.duration_ms} ms` : ""}
                </p>
              </div>
            </li>
          );
        })}
      </ol>
    </section>
  );
}
