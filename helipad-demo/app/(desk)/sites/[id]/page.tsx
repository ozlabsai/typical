import { notFound } from "next/navigation";
import { Inspection } from "@/components/inspection";
import { loadIndex, loadSite } from "@/lib/data";

// the static export (npm run build:static) renders one page per recorded site
export async function generateStaticParams() {
  return (await loadIndex()).sites.map((s) => ({ id: s.id }));
}

export default async function SitePage({ params }: PageProps<"/sites/[id]">) {
  const site = await loadSite((await params).id);
  if (!site) notFound();
  return <Inspection site={site} />;
}
