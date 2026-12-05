-- Store database: real Olist marketplace data (2016-2018) + support tables the agent works with.
DROP TABLE IF EXISTS audit_log, refunds, ticket_notes, tickets, payments, order_items, orders,
                     products, sellers, customers, store_meta CASCADE;

-- ---------------------------------------------------------------- store data (read-only for the agent)
CREATE TABLE customers (
    customer_id        text PRIMARY KEY,          -- one per order in Olist
    customer_unique_id text NOT NULL,             -- the actual person
    zip_prefix         text,
    city               text,
    state              char(2)
);
CREATE INDEX ON customers (customer_unique_id);

CREATE TABLE sellers (
    seller_id  text PRIMARY KEY,
    zip_prefix text,
    city       text,
    state      char(2)
);

CREATE TABLE products (
    product_id  text PRIMARY KEY,
    category    text,                             -- English category name
    weight_g    integer
);

CREATE TABLE orders (
    order_id           text PRIMARY KEY,
    customer_id        text NOT NULL REFERENCES customers,
    status             text NOT NULL,             -- delivered, shipped, canceled, invoiced, processing, ...
    purchased_at       timestamp NOT NULL,
    approved_at        timestamp,
    handed_to_carrier  timestamp,
    delivered_at       timestamp,
    estimated_delivery timestamp
);
CREATE INDEX ON orders (customer_id);

CREATE TABLE order_items (
    order_id   text NOT NULL REFERENCES orders,
    item_no    smallint NOT NULL,
    product_id text NOT NULL REFERENCES products,
    seller_id  text NOT NULL REFERENCES sellers,
    price      numeric(10,2) NOT NULL,
    freight    numeric(10,2) NOT NULL,
    PRIMARY KEY (order_id, item_no)
);

CREATE TABLE payments (
    order_id     text NOT NULL REFERENCES orders,
    seq          smallint NOT NULL,
    method       text NOT NULL,
    installments smallint,
    amount       numeric(10,2) NOT NULL,
    PRIMARY KEY (order_id, seq)
);

-- "Today" for the store. The data ends in 2018, so shipment questions are answered as of this date.
CREATE TABLE store_meta (key text PRIMARY KEY, value text NOT NULL);

-- ---------------------------------------------------------------- support data (the agent can write here)
CREATE TABLE tickets (
    ticket_id   serial PRIMARY KEY,
    order_id    text REFERENCES orders,
    subject     text NOT NULL,
    status      text NOT NULL DEFAULT 'open' CHECK (status IN ('open','waiting_on_customer','resolved')),
    created_at  timestamptz NOT NULL DEFAULT now(),
    updated_at  timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE ticket_notes (
    note_id    serial PRIMARY KEY,
    ticket_id  integer NOT NULL REFERENCES tickets,
    author     text NOT NULL,
    body       text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

-- Refunds are only *requested* by the agent. A human approves or rejects them.
CREATE TABLE refunds (
    refund_id    serial PRIMARY KEY,
    order_id     text NOT NULL REFERENCES orders,
    amount       numeric(10,2) NOT NULL CHECK (amount > 0),
    reason       text NOT NULL,
    status       text NOT NULL DEFAULT 'pending' CHECK (status IN ('pending','approved','rejected')),
    requested_by text NOT NULL,
    requested_at timestamptz NOT NULL DEFAULT now(),
    decided_by   text,
    decided_at   timestamptz
);

-- Every tool call is recorded: who called what, with which arguments, and what happened.
CREATE TABLE audit_log (
    id      bigserial PRIMARY KEY,
    at      timestamptz NOT NULL DEFAULT now(),
    actor   text NOT NULL,
    tool    text NOT NULL,
    args    jsonb NOT NULL,
    outcome text NOT NULL,          -- ok | error | blocked
    detail  text
);
