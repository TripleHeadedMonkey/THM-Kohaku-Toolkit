const credits = [
  {
    name: 'Triple Headed Monkey',
    role: 'Creator of this Kohaku Toolkit interface and integration.',
    label: 'Support THM Labs',
    href: 'https://whop.com/thm-labs/',
  },
  {
    name: 'KohakuBlueLeaf',
    role: 'Creator of LyCORIS and KohakuMossTrainer, the training engine used here.',
    label: 'Support KohakuBlueLeaf',
    href: 'https://buymeacoffee.com/kblueleaf',
  },
  {
    name: 'Ostris',
    role: 'Creator of AI Toolkit, whose interface and feature set inspired this project.',
    label: 'Support Ostris',
    href: 'https://ostris.com/support',
  },
] as const;

function SupportLink({ href, label }: { href: string; label: string }) {
  return (
    <a href={href} target="_blank" rel="noreferrer" className="inline-block text-sm font-semibold text-blue-300 hover:underline">
      {label}
    </a>
  );
}

export default function ProjectCredits() {
  const [creator, ...upstream] = credits;
  return (
    <section aria-label="Project support" className="border-t border-gray-800 px-4 py-3">
      <SupportLink href={creator.href} label={creator.label} />
      <p className="mt-0.5 text-xs text-gray-400">By {creator.name} · Powered by KohakuMossTrainer</p>
      <details className="mt-2">
        <summary className="cursor-pointer rounded px-1 py-1 text-xs text-gray-300 hover:bg-gray-800">
          Credits &amp; support
        </summary>
        <p className="mt-2 text-xs text-gray-400">{creator.role}</p>
        <ul className="mt-2 space-y-3">
          {upstream.map(({ name, role, label, href }) => (
            <li key={name}>
              <p className="text-sm font-medium text-gray-100">{name}</p>
              <p className="mt-0.5 text-xs text-gray-400">{role}</p>
              <SupportLink href={href} label={label} />
            </li>
          ))}
        </ul>
      </details>
    </section>
  );
}
