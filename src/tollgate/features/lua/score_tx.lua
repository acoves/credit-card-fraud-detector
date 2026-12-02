-- Atomic online feature update, read, and idempotency check in a single round trip.
-- KEYS[1] = resp:<transaction_id>
-- KEYS[2] = idem:<transaction_id>
-- KEYS[3] = last:{<card_id>}
-- KEYS[4] = nov:{<card_id>}:m
-- KEYS[5] = mfeat:<merchant_id>
--
-- ARGV[1] = idem_ttl_s
-- ARGV[2] = event_ts (epoch seconds)
-- ARGV[3] = amount
-- ARGV[4] = merchant_id
-- ARGV[5] = lat (or "")
-- ARGV[6] = lon (or "")
-- ARGV[7] = card_id
-- ARGV[8] = n_groups
-- ARGV[9..] = (bs, n_read, ttl) repeated n_groups times

local cached = redis.call('GET', KEYS[1])
if cached then
  return {'cached', tostring(cached)}
end

local idem_ttl = tonumber(ARGV[1])
local ok = redis.call('SET', KEYS[2], 'inflight', 'NX', 'EX', idem_ttl)
if not ok then
  return {'inflight'}
end

local event_ts = tonumber(ARGV[2])
local amount_str = ARGV[3]
local amount_num = tonumber(amount_str)
local merchant_id = ARGV[4]
local lat_str = ARGV[5]
local lon_str = ARGV[6]
local card_id = ARGV[7]
local n_groups = tonumber(ARGV[8])

local prev = redis.call('HMGET', KEYS[3], 'ts', 'lat', 'lon')
redis.call('HSET', KEYS[3], 'ts', ARGV[2], 'lat', lat_str, 'lon', lon_str)

local is_new = redis.call('SADD', KEYS[4], merchant_id)
local mvals = redis.call('HMGET', KEYS[5], 'count', 'distinct', 'asof')

local res = {
  'new',
  prev[1] and tostring(prev[1]) or '',
  prev[2] and tostring(prev[2]) or '',
  prev[3] and tostring(prev[3]) or '',
  tostring(is_new),
  mvals[1] and tostring(mvals[1]) or '0',
  mvals[2] and tostring(mvals[2]) or '0',
  mvals[3] and tostring(mvals[3]) or ''
}

local arg_idx = 9
local max_ttl = 0
for _ = 1, n_groups do
  local bs = tonumber(ARGV[arg_idx])
  local n_read = tonumber(ARGV[arg_idx + 1])
  local ttl = tonumber(ARGV[arg_idx + 2])
  arg_idx = arg_idx + 3
  if ttl > max_ttl then
    max_ttl = ttl
  end

  local cur_bucket = math.floor(event_ts / bs)
  local bkey = 'b:{' .. card_id .. '}:' .. tostring(bs) .. ':' .. tostring(cur_bucket)
  redis.call('HINCRBY', bkey, 'c', 1)
  redis.call('HINCRBYFLOAT', bkey, 's', amount_str)
  local cur_m = redis.call('HGET', bkey, 'm')
  if (not cur_m) or (amount_num > tonumber(cur_m)) then
    redis.call('HSET', bkey, 'm', amount_str)
  end
  redis.call('EXPIRE', bkey, ttl)

  for offset = 0, n_read - 1 do
    local rkey = 'b:{' .. card_id .. '}:' .. tostring(bs) .. ':' .. tostring(cur_bucket - offset)
    local vals = redis.call('HMGET', rkey, 'c', 's', 'm')
    res[#res + 1] = vals[1] and tostring(vals[1]) or '0'
    res[#res + 1] = vals[2] and tostring(vals[2]) or '0'
    res[#res + 1] = vals[3] and tostring(vals[3]) or '0'
  end
end

if max_ttl > 0 then
  redis.call('EXPIRE', KEYS[3], max_ttl)
  redis.call('EXPIRE', KEYS[4], max_ttl)
end

return res
