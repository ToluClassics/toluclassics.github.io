import type { APIRoute } from "astro";
import { getCollection } from "astro:content";
import { readFile } from "node:fs/promises";

export async function getStaticPaths() {
  const entries = await getCollection("writing", ({ data }) =>
    Boolean(data.notebookBranch) && (import.meta.env.DEV || !data.draft)
  );
  return entries.map(({ id }) => ({ params: { slug: id } }));
}

export const GET: APIRoute = async ({ params }) => {
  const source = await readFile(`src/notebooks/${params.slug}.ipynb`, "utf8");
  return new Response(source, { headers: { "Content-Type": "application/x-ipynb+json" } });
};
