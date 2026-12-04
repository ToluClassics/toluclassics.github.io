-- Run once in the Supabase SQL editor. No direct browser access to tables.
create table public.blog_posts (slug text primary key);
insert into public.blog_posts values
  ('easier-way-to-set-up-flash-attn'),
  ('encoding-tokenization-african-languages-utf-8'),
  ('simple-utility-context-caching-hugging-face');
create table public.blog_likes (
  post text not null references public.blog_posts(slug),
  visitor uuid not null references auth.users(id) on delete cascade,
  primary key (post, visitor)
);
create table public.blog_comments (
  id bigint generated always as identity primary key,
  post text not null references public.blog_posts(slug),
  visitor uuid references auth.users(id) on delete set null,
  name text not null check (char_length(trim(name)) between 1 and 80),
  body text not null check (char_length(trim(body)) between 1 and 3000),
  approved boolean not null default false,
  created_at timestamptz not null default now()
);
create index blog_comments_post_date on public.blog_comments(post, created_at) where approved;
create index blog_comments_visitor_date on public.blog_comments(visitor, created_at);
alter table public.blog_posts enable row level security;
alter table public.blog_likes enable row level security;
alter table public.blog_comments enable row level security;
revoke all on public.blog_posts, public.blog_likes, public.blog_comments from anon, authenticated;
revoke all on sequence public.blog_comments_id_seq from anon, authenticated;

create function public.blog_like_summary(post text) returns jsonb
language sql stable security definer set search_path = '' as $$
  select jsonb_build_object(
    'count', (select count(*) from public.blog_likes l where l.post = $1),
    'liked', exists(select 1 from public.blog_likes l where l.post = $1 and l.visitor = auth.uid())
  );
$$;
create function public.blog_read_comments(post text)
returns table(name text, body text, created_at timestamptz)
language sql stable security definer set search_path = '' as $$
  select c.name, c.body, c.created_at from public.blog_comments c
  where c.post = $1 and c.approved order by c.created_at desc, c.id desc limit 50;
$$;
create function public.blog_set_like(post text, desired boolean) returns void
language plpgsql security definer set search_path = '' as $$
begin
  if auth.uid() is null then raise exception 'Guest session required'; end if;
  if desired then
    insert into public.blog_likes(post, visitor) values ($1, auth.uid()) on conflict do nothing;
  else
    delete from public.blog_likes l where l.post = $1 and l.visitor = auth.uid();
  end if;
end;
$$;
create function public.blog_add_comment(post text, author_name text, comment_body text) returns void
language plpgsql security definer set search_path = '' as $$
begin
  if auth.uid() is null then raise exception 'Guest session required'; end if;
  -- Serialize submissions by visitor so concurrent requests cannot skip the limit.
  perform pg_advisory_xact_lock(hashtextextended(auth.uid()::text, 0));
  if exists(select 1 from public.blog_comments c
    where c.visitor = auth.uid() and c.created_at > now() - interval '1 minute') then
    raise exception 'Please wait a minute before commenting again';
  end if;
  insert into public.blog_comments(post, visitor, name, body)
    values ($1, auth.uid(), trim(author_name), trim(comment_body));
end;
$$;
revoke all on function public.blog_like_summary(text), public.blog_read_comments(text),
  public.blog_set_like(text, boolean), public.blog_add_comment(text, text, text) from public, anon, authenticated;
grant execute on function public.blog_like_summary(text), public.blog_read_comments(text) to anon, authenticated;
grant execute on function public.blog_set_like(text, boolean), public.blog_add_comment(text, text, text) to authenticated;
