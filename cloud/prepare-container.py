"""Adapt the pinned desktop launcher to an absolute, persisted database path.

Fail the image build if either integration point changes. Desktop source and defaults
stay unchanged.
"""
from pathlib import Path


def replace_once(path: str, before: str, after: str) -> None:
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if text.count(before) != 1:
        raise RuntimeError(f"Container compatibility marker changed in {path}")
    p.write_text(text.replace(before, after), encoding="utf-8")


replace_once("ui/prisma/schema.prisma", 'url      = "file:../../aitk_db.db"',
             'url      = env("THM_PRISMA_DB_URL")')
worker = Path("ui/cron/actions/startJob.ts").read_text(encoding="utf-8")
if "const db = toolkitDbPath();" in worker:
    resolver = Path("ui/cron/toolkitDb.ts").read_text(encoding="utf-8")
    if "process.env.KOHAKU_TOOLKIT_DB_PATH" not in resolver:
        raise RuntimeError("Container database resolver changed")
else:
    replace_once("ui/cron/actions/startJob.ts",
                 "const db = path.resolve(process.cwd(), '..', 'aitk_db.db');",
                 "const db = process.env.THM_DB_PATH || path.resolve(process.cwd(), '..', 'aitk_db.db');")
# Build without an external font fetch; the cloud image uses system fonts.
replace_once("ui/src/app/layout.tsx", "import { Inter } from 'next/font/google';\n", "")
replace_once("ui/src/app/layout.tsx", "const inter = Inter({ subsets: ['latin'] });\n", "")
replace_once("ui/src/app/layout.tsx", "<body className={inter.className}>", '<body className="font-sans">')
replace_once("ui/src/app/layout.tsx", "title: 'Ostris - AI Toolkit',", "title: 'THM Kohaku Toolkit',")
