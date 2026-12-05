# Short-path teacher guidance

Keep the 96-CTA short grid and bucket each query tile by its last row’s causal KV bound (16/32/64 for 34 tokens). Test whether less staging and MMA lower all five 34-token medians on repeat.
