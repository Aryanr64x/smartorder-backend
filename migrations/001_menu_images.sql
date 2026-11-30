-- Dish photos for the menu.
-- Run once in the Supabase SQL editor (Dashboard → SQL → New query).
--
-- image_url    public URL of the photo (Supabase Storage, bucket `menu-images`),
--              or NULL when the dish has no photo yet.
-- image_source 'own'     = photographed at / uploaded by this restaurant
--              'library' = generic photo of the dish (stock / web library). The
--                          guest app tags these "Representative photo".
--              NULL      = no photo (always NULL when image_url is NULL).

alter table public.menu
    add column if not exists image_url    text,
    add column if not exists image_source text;

alter table public.menu
    drop constraint if exists menu_image_source_check;
alter table public.menu
    add constraint menu_image_source_check
    check (
        (image_url is null and image_source is null)
        or (image_url is not null and image_source in ('own', 'library'))
    );

-- Public-read bucket for the photos. Writes only happen from the backend with
-- the secret key (which bypasses storage RLS), so no insert/update policies are
-- needed. 5 MB cap; jpeg / png / webp only.
insert into storage.buckets (id, name, public, file_size_limit, allowed_mime_types)
values ('menu-images', 'menu-images', true, 5242880,
        array['image/jpeg', 'image/png', 'image/webp'])
on conflict (id) do update
    set public             = excluded.public,
        file_size_limit    = excluded.file_size_limit,
        allowed_mime_types = excluded.allowed_mime_types;
