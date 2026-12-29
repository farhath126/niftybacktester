from datetime import date

from nifty_research.core.calendar import MarketCalendar
from nifty_research.core.config import load_market_specs_config
from nifty_research.data.bhavcopy import parse_bhavcopy_csv

SAMPLE_UDIFF = """TradDt,BizDt,Sgmt,Src,FinInstrmTp,FinInstrmId,ISIN,TckrSymb,SctySrs,XpryDt,FininstrmActlXpryDt,StrkPric,OptnTp,FinInstrmNm,OpnPric,HghPric,LwPric,ClsPric,LastPric,PrvsClsgPric,UndrlygPric,SttlmPric,OpnIntrst,ChngInOpnIntrst,TtlTradgVol,TtlTrfVal,TtlNbOfTxsExctd,SsnId,NewBrdLotQty
2025-06-02,2025-06-02,FO,NSE,IDO,1,,NIFTY,,2025-06-05,2025-06-05,24800.0,CE,NIFTY,168.0,222.75,89.05,192.6,192.6,190.0,24716.6,192.6,6711825,0,1614066,0,0,F1,75
2025-06-02,2025-06-02,FO,NSE,IDO,2,,NIFTY,,2025-07-31,2025-07-31,25800.0,CE,NIFTY,120.0,130.0,115.0,122.5,122.5,118.0,24716.6,122.5,50000,0,1200,0,0,F1,75
2025-06-02,2025-06-02,FO,NSE,IDO,3,,NIFTY,,2025-07-31,2025-07-31,26300.0,CE,NIFTY,0.0,0.0,0.0,45.0,45.0,45.0,24716.6,48.2,525,0,0,0,0,F1,75
2025-06-02,2025-06-02,FO,NSE,IDF,4,,NIFTY,,2025-07-31,2025-07-31,,XX,NIFTY,24800,24900,24700,24850,24850,24800,24716.6,24850,10000,0,500,0,0,F1,75
""".encode("utf-8")

SAMPLE_LEGACY = """INSTRUMENT,SYMBOL,EXPIRY_DT,STRIKE_PR,OPTION_TYP,OPEN,HIGH,LOW,CLOSE,SETTLE_PR,CONTRACTS,VAL_INLAKH,OPEN_INT,CHG_IN_OI,TIMESTAMP
OPTIDX,NIFTY,25-Jul-2024,24500,CE,200,220,190,210,210,500,100,25000,0,10-Jun-2024
OPTIDX,NIFTY,13-Jun-2024,24500,CE,100,110,90,95,95,5000,100,250000,0,10-Jun-2024
FUTIDX,NIFTY,25-Jul-2024,0,XX,24500,24600,24400,24550,24550,100,100,10000,0,10-Jun-2024
""".encode("utf-8")


def test_parse_udiff_filters_monthly_and_flags_zero_volume() -> None:
    cal = MarketCalendar(load_market_specs_config("config/market_specs.yaml"))
    df = parse_bhavcopy_csv(SAMPLE_UDIFF, underlying="NIFTY", monthly_only=True, calendar=cal)
    assert len(df) == 2  # Weekly 2025-06-05 and IDF futures dropped
    assert set(df["expiry_date"]) == {date(2025, 7, 31)}
    assert df.loc[df["strike"] == 26300.0, "is_zero_volume"].iloc[0]
    assert df.loc[df["strike"] == 26300.0, "settlement_price"].iloc[0] == 48.2
    assert df["spot"].iloc[0] == 24716.6
    assert df["lot_size_master"].iloc[0] == 75


def test_parse_legacy_filters_monthly_optidx() -> None:
    cal = MarketCalendar(load_market_specs_config("config/market_specs.yaml"))
    df = parse_bhavcopy_csv(SAMPLE_LEGACY, underlying="NIFTY", monthly_only=True, calendar=cal)
    assert len(df) == 1
    assert df["expiry_date"].iloc[0] == date(2024, 7, 25)
    assert df["strike"].iloc[0] == 24500.0
    assert df["option_type"].iloc[0] == "CE"
