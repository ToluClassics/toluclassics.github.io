import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { PGlite } from '@electric-sql/pglite';

test('guest engagement isolates visitors and keeps unapproved comments private', async () => {
  const db = new PGlite();
  try {
    await db.exec(`
      create role anon; create role authenticated;
      create schema auth; create table auth.users(id uuid primary key);
      create function auth.uid() returns uuid language sql as
      $$ select nullif(current_setting('request.jwt.claim.sub', true), '')::uuid $$;
      grant usage on schema auth to anon, authenticated;
      grant execute on function auth.uid() to anon, authenticated;
      insert into auth.users values ('00000000-0000-0000-0000-000000000001'), ('00000000-0000-0000-0000-000000000002');
    `);
    await db.exec(await readFile(new URL('../supabase/migrations/202612040001_blog_engagement.sql', import.meta.url), 'utf8'));
    const post = 'easier-way-to-set-up-flash-attn';
    const summary = async () => (await db.query('select public.blog_like_summary($1) as value', [post])).rows[0].value;
    await db.exec('set role anon');
    assert.deepEqual(await summary(), { count: 0, liked: false });
    await assert.rejects(db.query('select public.blog_set_like($1, true)', [post]), /permission denied/);
    await assert.rejects(db.query('select * from public.blog_comments'), /permission denied/);
    await db.exec("set role authenticated; set request.jwt.claim.sub = '00000000-0000-0000-0000-000000000001'");
    await db.query('select public.blog_set_like($1, true)', [post]);
    await db.query('select public.blog_set_like($1, true)', [post]);
    assert.deepEqual(await summary(), { count: 1, liked: true });
    await db.exec("set request.jwt.claim.sub = '00000000-0000-0000-0000-000000000002'");
    await db.query('select public.blog_set_like($1, false)', [post]);
    assert.deepEqual(await summary(), { count: 1, liked: false });
    await assert.rejects(db.query('select public.blog_set_like($1, true)', ['nonexistent-post']), /foreign key/);
    await assert.rejects(db.query('select public.blog_add_comment($1,$2,$3)', [post, ' ', 'Hi']), /check constraint/);
    await db.query('select public.blog_add_comment($1,$2,$3)', [post, 'Guest', '<script>alert(1)</script>']);
    assert.equal((await db.query('select * from public.blog_read_comments($1)', [post])).rows.length, 0);
    await assert.rejects(db.query('select public.blog_add_comment($1,$2,$3)', [post, 'Guest', 'Again']), /wait a minute/);
    await assert.rejects(db.exec('update public.blog_comments set approved = true'), /permission denied/);
    await db.exec('reset role; update public.blog_comments set approved = true; set role anon');
    assert.equal((await db.query('select * from public.blog_read_comments($1)', [post])).rows[0].body, '<script>alert(1)</script>');
    assert.equal((await db.query('select * from public.blog_read_comments($1)', ['simple-utility-context-caching-hugging-face'])).rows.length, 0);
    await db.exec("set role authenticated; set request.jwt.claim.sub = '00000000-0000-0000-0000-000000000001'");
    await db.query('select public.blog_set_like($1, false)', [post]);
    assert.deepEqual(await summary(), { count: 0, liked: false });
  } finally { await db.close(); }
});
