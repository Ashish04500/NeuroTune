import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import jwt
from dotenv import load_dotenv
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from pydantic import BaseModel, ConfigDict, Field, field_validator
from pwdlib import PasswordHash
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.database.db import get_db
from backend.database.models import College, Department, Student


load_dotenv(Path(__file__).resolve().parents[1] / ".env")


JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY")
JWT_ALGORITHM = os.getenv("JWT_ALGORITHM", "HS256")
ACCESS_TOKEN_EXPIRE_MINUTES = int(
    os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "60")
)

if not JWT_SECRET_KEY:
    raise RuntimeError("JWT_SECRET_KEY is missing from the .env file.")

password_hash = PasswordHash.recommended()
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/auth/login")

router = APIRouter(prefix="/api/auth", tags=["Authentication"])


class RegisterRequest(BaseModel):
    full_name: str = Field(min_length=2, max_length=150)
    email: str = Field(min_length=5, max_length=255)
    password: str = Field(min_length=8, max_length=128)
    college_name: str = Field(min_length=2, max_length=200)
    department: str = Field(min_length=2, max_length=150)
    course: str = Field(min_length=2, max_length=100)
    academic_year: str = Field(min_length=1, max_length=50)
    date_of_birth: date

    @field_validator(
        "full_name", "email", "college_name", "department",
        "course", "academic_year", mode="before"
    )
    @classmethod
    def normalize_text_fields(cls, value, info):
        if isinstance(value, str):
            value = value.strip()
            if info.field_name == "email":
                value = value.lower()
        return value

    @field_validator("date_of_birth")
    @classmethod
    def validate_student_age(cls, value: date):
        today = date.today()
        if value > today:
            raise ValueError("Date of birth cannot be in the future.")

        age = today.year - value.year
        if (today.month, today.day) < (value.month, value.day):
            age -= 1

        if age < 18 or age > 28:
            raise ValueError("NeuroTune registration is available only to students aged 18 to 28.")
        return value

    @field_validator("password")
    @classmethod
    def reject_blank_password(cls, value):
        if not value.strip():
            raise ValueError("Password cannot contain only whitespace.")
        return value


class LoginRequest(BaseModel):
    email: str
    password: str


class StudentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    student_id: int
    full_name: str
    email: str
    college_name: str
    department: str
    course: str
    academic_year: str


class AuthResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    student: StudentResponse


def student_response(student: Student) -> dict:
    return {
        "student_id": student.id,
        "full_name": student.full_name,
        "email": student.email,
        "college_name": student.college.name,
        "department": student.department.name,
        "course": student.course,
        "academic_year": student.academic_year,
    }


def create_access_token(student_id: int) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": str(student_id),
        "iat": now,
        "exp": now + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES),
    }
    return jwt.encode(payload, JWT_SECRET_KEY, algorithm=JWT_ALGORITHM)


def get_current_student(
    token: str = Depends(oauth2_scheme),
    db: Session = Depends(get_db),
) -> Student:
    credentials_error = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired authentication token.",
        headers={"WWW-Authenticate": "Bearer"},
    )

    try:
        payload = jwt.decode(
            token,
            JWT_SECRET_KEY,
            algorithms=[JWT_ALGORITHM],
            options={"require": ["exp", "sub"]},
        )
        subject = payload.get("sub")
        student_id = int(subject)
    except (jwt.InvalidTokenError, TypeError, ValueError):
        raise credentials_error

    student = db.get(Student, student_id)

    if student is None or not student.is_active:
        raise credentials_error

    return student


@router.post("/register", response_model=AuthResponse, status_code=201)
def register_student(
    payload: RegisterRequest,
    db: Session = Depends(get_db),
):
    email = payload.email.strip().lower()
    full_name = payload.full_name.strip()
    college_name = payload.college_name.strip()
    department_name = payload.department.strip()
    course = payload.course.strip()
    academic_year = payload.academic_year.strip()

    if not all((email, full_name, college_name, department_name, course, academic_year)):
        raise HTTPException(status_code=400, detail="Required fields cannot be blank.")

    if "@" not in email or "." not in email.rsplit("@", 1)[-1]:
        raise HTTPException(status_code=422, detail="Enter a valid email address.")

    existing = db.scalar(
        select(Student).where(func.lower(Student.email) == email)
    )
    if existing:
        raise HTTPException(status_code=409, detail="Email is already registered.")

    college = db.scalar(
        select(College).where(func.lower(College.name) == college_name.lower())
    )
    if college is None:
        college = College(name=college_name)
        db.add(college)
        db.flush()

    department = db.scalar(
        select(Department).where(
            Department.college_id == college.id,
            func.lower(Department.name) == department_name.lower(),
        )
    )
    if department is None:
        department = Department(
            college_id=college.id,
            name=department_name,
        )
        db.add(department)
        db.flush()

    student = Student(
        full_name=full_name,
        email=email,
        hashed_password=password_hash.hash(payload.password),
        college_id=college.id,
        department_id=department.id,
        course=course,
        academic_year=academic_year,
        date_of_birth=payload.date_of_birth,
    )

    try:
        db.add(student)
        db.commit()
        db.refresh(student)
    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=409,
            detail="Registration conflict. Check the email and institution details.",
        )

    return {
        "access_token": create_access_token(student.id),
        "student": student_response(student),
    }


@router.post("/login", response_model=AuthResponse)
def login_student(
    payload: LoginRequest,
    db: Session = Depends(get_db),
):
    email = payload.email.strip().lower()
    student = db.scalar(
        select(Student).where(func.lower(Student.email) == email)
    )

    if (
        student is None
        or not student.is_active
        or not password_hash.verify(payload.password, student.hashed_password)
    ):
        raise HTTPException(
            status_code=401,
            detail="Incorrect email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return {
        "access_token": create_access_token(student.id),
        "student": student_response(student),
    }


@router.get("/me", response_model=StudentResponse)
def read_current_student(
    student: Student = Depends(get_current_student),
):
    return student_response(student)
