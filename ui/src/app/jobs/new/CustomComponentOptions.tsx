import { useEffect, useState } from 'react';
import { Checkbox, FormGroup, NumberInput, SelectInput, TextInput } from '@/components/formInputs';

type Field = { type: 'number' | 'integer' | 'boolean' | 'choice' | 'text'; label: string; default: number | string | boolean; min?: number; max?: number; choices?: string[] };
export type CustomComponent = { name: string; kind: 'optimizer' | 'scheduler' | 'timestep' | 'weighting' | 'loss' | 'caption' | 'dataset' | 'planner' | 'mask' | 'conditioning' | 'update' | 'adapter' | 'full_weight'; label: string; description?: string; fields: Record<string, Field>; sha256: string };
type Catalog = { components: CustomComponent[]; errors: string[] };
export const isCustomComponent = (name: unknown): name is string => typeof name === 'string' && name.startsWith('custom_');

export function useCustomComponents(kind: CustomComponent['kind'], selected: unknown) {
  const [data, setData] = useState<Catalog>({ components: [], errors: [] });
  const [revision,setRevision] = useState(0);
  useEffect(() => {
    let active = true;
    fetch('/api/kohaku/custom-components', { cache: 'no-store' })
      .then(response => response.json())
      .then(result => {
        if (active && Array.isArray(result.components) && Array.isArray(result.errors)) setData(result);
      })
      .catch(() => { if (active) setData({ components: [], errors: ['Could not read local component catalog'] }); });
    return () => { active = false; };
  }, [revision]);
  const components = data.components.filter(c => c.kind === kind);
  const options = components.map(c => ({ value: c.name, label: c.label + ' (local extension)' }));
  if (isCustomComponent(selected) && !components.some(c => c.name === selected))
    options.push({ value: selected, label: selected + ' (not installed)' });
  return { options, components, component: components.find(c => c.name === selected), errors: data.errors,
    refresh: () => setRevision(value => value + 1) };
}

export function CustomComponentFields({ component, selected, errors, values, onChange, refresh }: {
  component?: CustomComponent; selected: unknown; errors: string[];
  values: Record<string, unknown>; onChange: (name: string, value: unknown) => void; refresh: () => void;
}) {
  const refreshButton = <button type="button" onClick={refresh} className="text-xs text-gray-400 underline">Refresh local components</button>;
  if (!component) return <div>
    {refreshButton}
    {isCustomComponent(selected) && <p className="text-sm text-amber-300">Install the selected local component before starting.</p>}
    {errors.map(error => <p key={error} className="text-xs text-amber-300">{error}</p>)}
  </div>;
  return <FormGroup label={component.label + ' settings'}>
    {refreshButton}
    {values.component_sha256!==component.sha256 && <button type="button" className="text-xs text-amber-300 underline"
      onClick={() => onChange('component_sha256',component.sha256)}>Use discovered component version</button>}
    {component.description && <p className="text-xs text-gray-400">{component.description}</p>}
    {errors.map(error => <p key={error} className="text-xs text-amber-300">{error}</p>)}
    {Object.entries(component.fields).map(([key, field]) => {
      const value = values[key] ?? field.default;
      if (field.type === 'boolean') return <Checkbox key={key} label={field.label} checked={Boolean(value)} onChange={v => onChange(key, v)} />;
      if (field.type === 'text') return <TextInput key={key} label={field.label} value={String(value)} onChange={v => onChange(key,v ?? '')} />;
      if (field.type === 'choice') return <SelectInput key={key} label={field.label} value={String(value)}
        options={(field.choices ?? []).map(choice => ({ value: choice, label: choice }))} onChange={v => onChange(key,v)} />;
      return <NumberInput key={key} label={field.label} min={field.min} max={field.max} step={field.type === 'integer' ? 1 : undefined}
        value={typeof value === 'number' ? value : Number(field.default)} onChange={v => onChange(key, v ?? field.default)} />;
    })}
  </FormGroup>;
}
