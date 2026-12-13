import { redirect } from "next/navigation";
import { NotFound } from "@/components/not-found";
import { loadIndex } from "@/lib/data";

export default async function Home() {
  const { sites } = await loadIndex();
  if (!sites.length) return <NotFound empty />;
  redirect(`/sites/${sites[0].id}`);
}
