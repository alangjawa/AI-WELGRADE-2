-- AI-WELGRADE lecturer verification. Run once in Supabase: SQL Editor > New query > paste > Run.
-- Row Level Security is on with no policies: only the app's server-side key can read or write.

create table if not exists lecturers (
  id uuid primary key,
  name text not null,
  email text not null unique,
  pin_hash text not null,
  active boolean not null default true,
  failed_attempts int not null default 0,
  locked_until timestamptz,
  created_at timestamptz not null default now()
);

create table if not exists submissions (
  id uuid primary key,
  student_name text not null,
  student_email text not null,
  class text not null,
  welding_process text,
  project_type text not null,
  image_url text not null,                 -- file name in the private "welds" bucket
  ai_class text not null check (ai_class in ('good_weld','moderate_weld','bad_weld')),
  ai_confidence double precision not null,
  ai_scores json not null,                 -- json (not jsonb) keeps the rubric order
  lecturer_class text check (lecturer_class in ('good_weld','moderate_weld','bad_weld')),
  final_scores json,
  lecturer_comment text,
  reject_reason text,
  lecturer_id uuid not null references lecturers(id),
  status text not null default 'pending' check (status in ('pending','verified','rejected')),
  is_duplicate boolean not null default false,
  bulk_verified boolean not null default false,
  consent_pdpa boolean not null check (consent_pdpa),
  consent_dataset boolean not null default false,
  app_version text,
  created_at timestamptz not null default now(),
  verified_at timestamptz
);
create index if not exists submissions_lecturer on submissions (lecturer_id, status);
create index if not exists submissions_created on submissions (created_at);

create table if not exists login_tokens (
  id uuid primary key,
  lecturer_id uuid not null references lecturers(id),
  token_hash text not null unique,
  expires_at timestamptz not null,
  used boolean not null default false,
  created_at timestamptz not null default now()
);

create table if not exists audit_log (
  id uuid primary key,
  submission_id uuid,                      -- no foreign key: the log outlives a deleted record
  actor text not null,
  action text not null,
  detail json,
  created_at timestamptz not null default now()
);
create index if not exists audit_action on audit_log (action, created_at);

alter table lecturers enable row level security;
alter table submissions enable row level security;
alter table login_tokens enable row level security;
alter table audit_log enable row level security;

-- Some projects do not give the API roles access to new tables by default: allow the server key only.
grant usage on schema public to service_role;
grant select, insert, update, delete on lecturers, submissions, login_tokens, audit_log to service_role;
revoke all on lecturers, submissions, login_tokens, audit_log from anon, authenticated;

insert into storage.buckets (id, name, public) values ('welds', 'welds', false) on conflict (id) do nothing;
