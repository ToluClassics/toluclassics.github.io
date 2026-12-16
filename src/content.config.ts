import { defineCollection } from "astro:content";
import { glob } from "astro/loaders";
import { z } from "astro/zod";

const writing = defineCollection({
  loader: glob({ pattern: "**/*.md", base: "./src/content/writing" }),
  schema: z.object({
    title: z.string(),
    description: z.string(),
    publishedAt: z.coerce.date(),
    updatedAt: z.coerce.date().optional(),
    draft: z.boolean().default(true),
    notebookBranch: z.string().optional(),
    topics: z.array(z.string()),
    featured: z.boolean().default(false),
    readingMinutes: z.number().int().positive()
  })
});

export const collections = { writing };
