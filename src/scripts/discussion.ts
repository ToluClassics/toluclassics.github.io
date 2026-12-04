import { createClient } from "@supabase/supabase-js";

export async function initializeDiscussion(section: HTMLElement) {
  const status = section.querySelector<HTMLElement>("[data-status]")!;
  const like = section.querySelector<HTMLButtonElement>("[data-like]")!;
  const count = section.querySelector<HTMLElement>("[data-count]")!;
  const list = section.querySelector<HTMLOListElement>("[data-comments]")!;
  const form = section.querySelector<HTMLFormElement>("form")!;
  const submit = form.querySelector<HTMLButtonElement>("[type=submit]")!;
  const slug = section.dataset.slug!;
  let liked = false;
  let busy = false;
  try {
    const client = createClient(section.dataset.url!, section.dataset.key!);
    async function rpc(name: string, args: Record<string, unknown>) {
      const { data, error } = await client.rpc(name, args);
      if (error) throw error;
      return data;
    }
    async function ensureGuest() {
      const { data, error } = await client.auth.getSession();
      if (error) throw error;
      if (!data.session) {
        const { error } = await client.auth.signInAnonymously();
        if (error) throw error;
      }
    }
    async function refreshLikes() {
      const result = await rpc("blog_like_summary", { post: slug });
      count.textContent = String(result.count);
      liked = result.liked;
      like.setAttribute("aria-pressed", String(liked));
    }
    const comments = await rpc("blog_read_comments", { post: slug });
    for (const comment of comments) {
      const item = document.createElement("li");
      const name = document.createElement("strong");
      const date = document.createElement("time");
      const body = document.createElement("p");
      // User input is always text, never HTML.
      name.textContent = comment.name;
      date.dateTime = comment.created_at;
      date.textContent = new Date(comment.created_at).toLocaleDateString();
      body.textContent = comment.body;
      item.append(name, date, body);
      list.append(item);
    }
    await refreshLikes();
    status.textContent = comments.length ? "" : "No comments yet. Start the conversation.";
    like.disabled = false;
    submit.disabled = false;

    like.addEventListener("click", async () => {
      if (busy) return;
      busy = true;
      like.disabled = true;
      try {
        await ensureGuest();
        // Refresh first: this browser may have reacted in another tab.
        await refreshLikes();
        await rpc("blog_set_like", { post: slug, desired: !liked });
        await refreshLikes();
        status.textContent = liked ? "Thanks for the like!" : "Like removed.";
      } catch {
        status.textContent = "Could not update your like. Please reload and try again.";
      } finally { busy = false; like.disabled = false; }
    });
    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      if (busy) return;
      const fields = new FormData(form);
      const name = String(fields.get("name") ?? "").trim();
      const body = String(fields.get("body") ?? "").trim();
      if (!name || !body) { status.textContent = "Please enter your name and comment."; return; }
      busy = true;
      submit.disabled = true;
      try {
        await ensureGuest();
        await rpc("blog_add_comment", { post: slug, author_name: name, comment_body: body });
        form.reset();
        status.textContent = "Thank you! Your comment is awaiting review.";
      } catch {
        status.textContent = "Could not submit your comment. Wait a minute and try again; your text has been kept.";
      } finally { busy = false; submit.disabled = false; }
    });
  } catch {
    status.textContent = "Comments and likes are temporarily unavailable. Please reload to try again.";
  }
}
