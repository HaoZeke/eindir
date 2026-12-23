``Bounds::mkpoint`` panicked when a coordinate had ``low[i] == high[i]``, which ``Bounds::new`` accepts.
It now returns that value for the coordinate and draws the others as before.
