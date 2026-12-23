import { SelectInput } from '@/components/formInputs';
import { CustomComponentFields, useCustomComponents } from './CustomComponentOptions';

type Props = {
  kind: 'caption' | 'dataset' | 'planner' | 'mask' | 'conditioning' | 'update' | 'full_weight';
  label: string;
  selected?: string | null;
  values?: Record<string, unknown>;
  setSelected: (value: string | null, params: Record<string, unknown>) => void;
  setField: (name: string, value: unknown) => void;
};

export default function DataComponentSelector({ kind, label, selected, values, setSelected, setField }: Props) {
  const custom=useCustomComponents(kind,selected);
  return <div>
    <SelectInput label={label} value={selected ?? 'native'}
      options={[{value:'native',label:'Default (native settings)'},...custom.options]}
      onChange={value => {
        if (value===selected) return;
        const component=custom.components.find(c=>c.name===value);
        setSelected(value==='native' ? null : value, component ? {component_sha256:component.sha256} : {});
      }} />
    <CustomComponentFields component={custom.component} selected={selected} values={values ?? {}}
      errors={custom.errors} refresh={custom.refresh} onChange={setField} />
  </div>;
}
