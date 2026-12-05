# Refund and support policy

This is the policy for the demo store. Amounts are in Brazilian reais (R$), the currency of the order data.
The limits below are enforced by the `request_refund` tool itself, not only by the agent's instructions.

## Who decides a refund
The support agent can only *request* a refund. Every refund stays pending until a human from the
payments team approves or rejects it. The agent cannot approve refunds and cannot change a decision.

## Canceled or unavailable orders
If an order was canceled or the product was unavailable, the customer can get back everything they paid.
Reason code: `canceled_order`. Maximum: the full amount paid.

## Late delivery
If an order arrived after the estimated delivery date, or is still in transit and the estimated date has
passed, the customer can get the shipping cost (freight) back as compensation.
Reason code: `late_delivery`. Maximum: the freight paid for the order.

## Order not delivered
If an order is still not delivered 30 or more days after the estimated delivery date, it is treated as lost
and the customer can get back everything they paid.
Reason code: `not_delivered`. Maximum: the full amount paid.

## Damaged or wrong item
If the customer received a damaged or wrong item, they can request a refund of the item price within
30 days of delivery. Freight is not refunded in this case. The payments team may ask for photos before
approving.
Reason code: `damaged_or_wrong_item`. Maximum: the item prices of the order.

## One open refund per order
An order can have only one pending refund request at a time. The total of all approved and pending refunds
can never be more than the amount the customer paid.

## Tickets
Every customer conversation that needs follow-up gets a ticket linked to the order. Write a short note
for each action taken, so the next person can see what happened without asking the customer again.

## Privacy
Only share order details with the customer who placed the order. Never share another customer's orders,
address or payment details.
