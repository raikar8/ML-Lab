from helpers import key_of, load

m = load(key_of(__file__))


def test_level1_accounts():
    b = m.Bank()
    assert b.create_account(1, "a") is True and b.create_account(2, "a") is False
    assert b.create_account(3, "b") is True
    assert b.deposit(4, "a", 100) == 100 and b.deposit(5, "zz", 5) is None
    assert b.transfer(6, "a", "b", 30) == 70
    assert b.transfer(7, "a", "b", 1000) is None          # insufficient
    assert b.transfer(8, "a", "a", 1) is None and b.transfer(9, "a", "zz", 1) is None
    assert b.deposit(10, "b", 0) == 30


def test_level2_top_spenders():
    b = m.Bank()
    for i, a in enumerate("abcd"):
        b.create_account(i, a)
        b.deposit(10 + i, a, 100)
    b.transfer(20, "a", "b", 40)
    b.transfer(21, "c", "b", 40)
    b.transfer(22, "b", "d", 10)
    assert b.top_spenders(30, 3) == ["a(40)", "c(40)", "b(10)"]
    assert b.top_spenders(31, 10) == ["a(40)", "c(40)", "b(10)", "d(0)"]


def test_level3_scheduled_payments():
    b = m.Bank()
    b.create_account(1, "a")
    b.deposit(2, "a", 100)
    p1 = b.schedule_payment(3, "a", 30, 10)                 # due 13
    p2 = b.schedule_payment(4, "a", 80, 9)                  # due 13, created later
    assert (p1, p2) == ("payment1", "payment2")
    assert b.schedule_payment(5, "nope", 1, 1) is None
    assert b.deposit(12, "a", 0) == 100                     # nothing due yet
    assert b.deposit(13, "a", 0) == 70                      # p1 ran (30); p2 (80) skipped: only 70 left
    assert b.top_spenders(14, 1) == ["a(30)"]
    p3 = b.schedule_payment(15, "a", 10, 5)
    assert b.cancel_payment(16, "b", p3) is False and b.cancel_payment(16, "a", p3) is True
    assert b.cancel_payment(17, "a", p3) is False
    assert b.deposit(30, "a", 0) == 70


def test_level4_merge_and_history():
    b = m.Bank()
    b.create_account(1, "a"); b.create_account(2, "b")
    b.deposit(3, "a", 50); b.deposit(4, "b", 70)
    b.transfer(5, "b", "a", 20)                             # a=70, b=50, b outgoing 20
    pid = b.schedule_payment(6, "b", 15, 10)                # due 16, moves to a on merge
    assert b.merge_accounts(8, "a", "b") is True and b.merge_accounts(9, "a", "b") is False
    assert b.deposit(10, "b", 1) is None
    assert b.deposit(11, "a", 0) == 120
    assert b.top_spenders(12, 2) == ["a(20)"]
    assert b.deposit(16, "a", 0) == 105                     # merged payment ran from a
    assert b.cancel_payment(17, "a", pid) is False          # already executed
    assert b.balance_at(18, "b", 5) == 50 and b.balance_at(18, "b", 8) is None
    assert b.balance_at(18, "a", 2) == 0 and b.balance_at(18, "a", 0) is None
    assert b.balance_at(18, "a", 9) == 120 and b.balance_at(18, "a", 16) == 105
    assert b.create_account(19, "b") is True                # the id can be reused
    assert b.balance_at(20, "b", 19) == 0 and b.balance_at(20, "b", 4) == 70
