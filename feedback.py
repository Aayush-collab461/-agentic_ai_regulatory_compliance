from sqlalchemy import create_engine, Column, Integer, String, Text, DateTime, Float
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime

Base = declarative_base()
engine = create_engine("sqlite:///feedback.db")
Session = sessionmaker(bind=engine)

class ReportFeedback(Base):
    __tablename__ = "feedback"
    id = Column(Integer, primary_key=True)
    use_case = Column(String(50))       # 'regulation' or 'expense'
    filename = Column(String(200))
    ai_report = Column(Text)
    officer_rating = Column(Integer)    # 1-5 stars
    officer_comment = Column(Text)
    was_accurate = Column(String(10))   # 'yes', 'no', 'partial'
    created_at = Column(DateTime, default=datetime.now)

Base.metadata.create_all(engine)

def save_feedback(use_case, filename, ai_report, rating, comment, accurate):
    session = Session()
    fb = ReportFeedback(
        use_case=use_case,
        filename=filename,
        ai_report=ai_report,
        officer_rating=rating,
        officer_comment=comment,
        was_accurate=accurate
    )
    session.add(fb)
    session.commit()
    session.close()
    print(f"✅ Feedback saved for {filename}")

def get_feedback_stats():
    session = Session()
    all_fb = session.query(ReportFeedback).all()
    if not all_fb:
        return {"total": 0, "avg_rating": 0, "accuracy_rate": 0}
    
    avg_rating = sum(f.officer_rating for f in all_fb) / len(all_fb)
    accurate_count = sum(1 for f in all_fb if f.was_accurate == 'yes')
    
    session.close()
    return {
        "total": len(all_fb),
        "avg_rating": round(avg_rating, 1),
        "accuracy_rate": round((accurate_count / len(all_fb)) * 100, 1)
    }