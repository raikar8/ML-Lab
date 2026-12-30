from helpers import key_of, load

m = load(key_of(__file__))


def test_level1():
    c = m.CreditLedger()
    c.grant(0, "u", 100, 50)
    assert c.balance(10, "u") == 100
    assert c.spend(10, "u", 30) is True and c.spend(11, "u", 80) is False   # all or nothing
    assert c.balance(12, "u") == 70 and c.balance(60, "u") == 0
    assert c.balance(5, "nobody") == 0 and c.spend(5, "nobody", 1) is False


def test_level2_earliest_expiry_first_and_expired():
    c = m.CreditLedger()
    c.grant(0, "u", 50, 100)
    c.grant(0, "u", 50, 20)                       # expires first, so it is spent first
    assert c.spend(10, "u", 60) is True           # 50 from the t=20 grant, 10 from the t=100 grant
    assert c.balance(19, "u") == 40 and c.balance(20, "u") == 40
    assert c.expired(30, "u") == 0
    c.grant(30, "u", 25, 40)
    assert c.balance(35, "u") == 65 and c.expired(40, "u") == 25 and c.expired(39, "u") == 0
    assert c.expired(100, "u") == 25 + 40


def test_level3_out_of_order():
    c = m.CreditLedger()
    assert c.spend(10, "u", 30) is False          # nothing granted yet
    c.grant(5, "u", 40, 100)                      # arrives late, but happened before the spend
    assert c.balance(20, "u") == 10               # the replayed spend at t=10 is now accepted
    assert c.spend(8, "u", 20) is True            # t=8 comes before t=10 in the replay
    assert c.balance(9, "u") == 20 and c.balance(20, "u") == 20   # ... so the t=10 spend of 30 is now rejected
    c.grant(10, "u", 15, 12)                      # same time as the spend: grants first
    assert c.balance(11, "u") == 5 and c.expired(12, "u") == 0
