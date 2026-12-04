# Guest comments and likes

Every writing article uses `ArticleDiscussion`. Supabase stores shared counts and
comments. Readers do not enter credentials or need GitHub accounts: an anonymous
session is created only when they comment or like. The browser keeps that session.
The public project URL and publishable key are configured in `src/config.ts`.
Deployment variables can override these defaults. Neither value grants database
administration access. Before deploying, complete the migration and anonymous
sign-in steps below; otherwise the section shows its unavailable state.

## Activate

1. Open the configured [Supabase project](https://supabase.com/dashboard/project/ldygngzgaztiigsdasby).
2. Run `supabase/migrations/202612040001_blog_engagement.sql` in its SQL editor.
3. Under Authentication, enable **Anonymous Sign-Ins**. Keep the default auth
   rate limits. This implementation does not include a CAPTCHA widget; if you
   enable CAPTCHA, add its token to `signInAnonymously` before deploying.
4. Copy the project URL and **publishable** key (the legacy public `anon` key
   also works). Never use a secret or `service_role` key in the website.
5. The supplied public connection values are already in `src/config.ts`, so no
   GitHub variables are required. To override them, add Actions variables
   `PUBLIC_SUPABASE_URL` and `PUBLIC_SUPABASE_PUBLISHABLE_KEY`. Locally, copy
   `.env.example` to `.env` and fill in both values to override the defaults.
6. Run `npm run check` and `npm run build`, then deploy the branch through the
   existing GitHub Pages workflow.

## Moderation and new posts

Comments are held for review. In the Supabase table editor, open `blog_comments`
and set `approved` to true to publish a comment. Delete spam there. Visitors
cannot approve comments, edit counts, or read pending comments/visitor IDs.
The page shows the latest 50 approved comments, newest first.

When publishing a new post, register its slug in the SQL editor:

```sql
insert into public.blog_posts(slug) values ('your-new-post-slug') on conflict do nothing;
```

Existing post slugs are registered in the migration. Keep slugs stable so their
likes and comments remain associated. No visitor-facing account administration
or sign-in page is needed.

## Behavior and limitations

- Likes can be toggled and persist across reloads. The database enforces one per
  post and anonymous session. Clearing browser data or switching devices permits
  another like; this is not one vote per human.
- Comment submissions have a server-side one-minute cooldown per session, length
  limits, and moderation. Anonymous sessions can be recreated; this is basic abuse
  mitigation, not comprehensive bot prevention. Monitor usage and pending comments.
- The browser renders comments as plain text, never HTML. SQL functions derive the
  visitor from the authenticated session, not a client-supplied ID. Raw tables are
  protected by RLS with direct browser privileges revoked.
- Reading does not create anonymous users. Supabase handles session refresh.
- Free projects may pause after inactivity; the UI reports unavailable data rather
  than showing fake zero counts. See https://supabase.com/pricing for current limits.

## Verify after configuration

Open two posts and verify independent counts. Like, reload, unlike, and reload.
Post a comment, check it is pending and not public, approve it, and reload. Verify
another browser cannot change that like or approve comments. Check a second quick
comment is rejected, script-like text is displayed literally, and dark/mobile
layouts remain usable. Blocking the API must show an unavailable message; a failed
submission must preserve the typed comment.

## Live setup status

The initial migration has been applied to `ldygngzgaztiigsdasby`. Public comment
reads and like summaries have been verified through the live Data API. Do not
rerun the initial SQL against this project.

The database advisor flags RLS without policies and callable SECURITY DEFINER
functions. These are intentional in this RPC-only design: direct table grants
are revoked, read RPCs return only approved comments and aggregate counts, and
write RPCs check `auth.uid()` and derive ownership server-side. Functions use an
empty search path and explicit role grants. See the advisor explanations:
https://supabase.com/docs/guides/database/database-linter?lint=0008_rls_enabled_no_policy
https://supabase.com/docs/guides/database/database-linter?lint=0028_anon_security_definer_function_executable
https://supabase.com/docs/guides/database/database-linter?lint=0029_authenticated_security_definer_function_executable
