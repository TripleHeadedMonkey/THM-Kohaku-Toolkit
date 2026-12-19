import { contrastScheduleError, editableContrastRows, maxContrastRows, type ContrastRow } from './contrastSchedule';

export default function ContrastScheduleEditor({ value, strength, enabled, arch, onChange }: {
  value: unknown; strength: unknown; enabled: unknown; arch: string | undefined; onChange: (value: unknown) => void;
}) {
  const active = value != null && (!Array.isArray(value) || value.length > 0);
  const rows = active ? editableContrastRows(value) : [];
  const error = contrastScheduleError(value, enabled, arch);
  const field = 'rounded bg-gray-800 border border-gray-600 px-2 py-1 w-full';
  const button = 'rounded bg-gray-700 px-2 py-1 disabled:opacity-50';
  const update = (index: number, column: 0 | 1, nextValue: string) => {
    if (!rows) return;
    const next = rows.map((row, i): ContrastRow => i !== index
      ? row
      : column === 0
        ? [nextValue === '' ? null : Number(nextValue), row[1]]
        : [row[0], nextValue === '' ? null : Number(nextValue)]);
    onChange(next);
  };
  return <fieldset className="md:col-span-2 border border-gray-600 rounded p-3 space-y-2">
    <legend className="text-sm font-medium">Positive contrast schedule</legend>
    <p className="text-xs text-gray-400">Set contrast strengths at specific training steps. Strength moves smoothly between steps and stays at the last value. On resume, keep the same keyframes and blend.</p>
    <p className="text-xs text-gray-400">Verified profile: single-device BF16 MOSS Base LoRA with AdamW and MSE. The job settings check reports incompatible options.</p>
    {!active && <button type="button" className={button} onClick={() =>
      onChange([[0, typeof strength === 'number' && strength >= 0 && strength <= 10 ? strength : 1.5], [50, 1]])
    }>Add contrast schedule</button>}
    {active && <button type="button" className={button} onClick={() => onChange(undefined)}>Use fixed strength instead</button>}
    {active && rows?.map(([step, amount], index) => <div key={index} className="grid grid-cols-[1fr_1fr_auto] items-end gap-2">
      <label className="text-xs">Training step {index + 1}
        <input className={field} type="number" min={0} step={1} value={step ?? ''} readOnly={index === 0}
          onChange={e => update(index, 0, e.target.value)} />
      </label>
      <label className="text-xs">Contrast strength {index + 1}
        <input className={field} type="number" min={0} max={10} step="any" value={amount ?? ''}
          onChange={e => update(index, 1, e.target.value)} />
      </label>
      {index > 0 && <button type="button" className={button} aria-label={'Remove keyframe ' + (index + 1)}
        onClick={() => onChange(rows.filter((_, i) => i !== index))}>Remove</button>}
    </div>)}
    {active && rows && <button type="button" className={button} disabled={rows.length >= maxContrastRows}
      onClick={() => {
        const [step, amount] = rows[rows.length - 1];
        onChange([...rows, [step != null && Number.isSafeInteger(step + 50) ? step + 50 : null, amount]]);
      }}>Add keyframe</button>}
    {active && !rows && <p className="text-xs text-gray-400">This saved schedule cannot be shown as rows. Clear it here or correct it in Advanced view.</p>}
    {error && <p className="text-sm text-red-300" role="alert">{error}</p>}
  </fieldset>;
}
