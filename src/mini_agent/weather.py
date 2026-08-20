from __future__ import annotations

import json
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any

from mini_agent.models import ToolResult


WEATHER_DATABASE: dict[str, dict[str, object]] = {
    "北京": {
        "condition": "晴",
        "temperature_c": 28,
        "humidity": "42%",
        "wind": "东北风 2 级",
        "advice": "适合通勤和短途户外活动，注意补水。",
    },
    "上海": {
        "condition": "多云",
        "temperature_c": 30,
        "humidity": "65%",
        "wind": "东南风 3 级",
        "advice": "体感略闷，建议带伞并选择透气衣物。",
    },
    "广州": {
        "condition": "阵雨",
        "temperature_c": 31,
        "humidity": "78%",
        "wind": "南风 2 级",
        "advice": "出门带伞，路面湿滑时注意安全。",
    },
    "深圳": {
        "condition": "小雨",
        "temperature_c": 29,
        "humidity": "80%",
        "wind": "东风 3 级",
        "advice": "雨具必备，户外运动建议改到室内。",
    },
    "杭州": {
        "condition": "阴",
        "temperature_c": 27,
        "humidity": "70%",
        "wind": "北风 2 级",
        "advice": "天气平稳，早晚可能稍凉。",
    },
    "成都": {
        "condition": "多云",
        "temperature_c": 26,
        "humidity": "68%",
        "wind": "微风",
        "advice": "适合外出，长时间在户外仍建议防晒。",
    },
}


class WeatherClientError(RuntimeError):
    pass


class MockWeatherClient:
    def query(self, city: str) -> ToolResult:
        city = city.strip()
        if not city:
            raise ValueError("city is required")

        weather = WEATHER_DATABASE.get(
            city,
            {
                "condition": "多云",
                "temperature_c": 26,
                "humidity": "60%",
                "wind": "微风",
                "advice": "这是本地模拟数据。接入真实天气 API 后可返回实时结果。",
            },
        )
        content = (
            f"{city}天气：{weather['condition']}，"
            f"{weather['temperature_c']}°C，湿度 {weather['humidity']}，"
            f"{weather['wind']}。建议：{weather['advice']}"
        )
        return ToolResult(
            name="get_weather",
            content=content,
            data={"city": city, "provider": "mock", **weather},
        )


@dataclass(frozen=True)
class OpenMeteoWeatherClient:
    timeout_seconds: float = 10.0

    def query(self, city: str) -> ToolResult:
        city = city.strip()
        if not city:
            raise ValueError("city is required")

        location = self._geocode(city)
        forecast = self._forecast(location["latitude"], location["longitude"])
        current = forecast.get("current", {})
        if not isinstance(current, dict):
            raise WeatherClientError(f"Unexpected forecast response: {forecast}")

        weather_code = int(current.get("weather_code", -1))
        condition = weather_code_to_text(weather_code)
        temperature_c = current.get("temperature_2m")
        humidity = current.get("relative_humidity_2m")
        wind_speed = current.get("wind_speed_10m")
        wind_direction = current.get("wind_direction_10m")
        wind = format_wind(wind_direction, wind_speed)
        advice = weather_advice(weather_code, temperature_c)
        resolved_name = format_location_name(location)

        content = (
            f"{resolved_name}实时天气：{condition}，"
            f"{temperature_c}°C，湿度 {humidity}%，{wind}。"
            f"建议：{advice} 数据源：Open-Meteo。"
        )
        return ToolResult(
            name="get_weather",
            content=content,
            data={
                "city": city,
                "provider": "open_meteo",
                "resolved_name": resolved_name,
                "condition": condition,
                "temperature_c": temperature_c,
                "humidity": humidity,
                "wind": wind,
                "advice": advice,
                "time": current.get("time"),
                "latitude": location["latitude"],
                "longitude": location["longitude"],
            },
        )

    def _geocode(self, city: str) -> dict[str, Any]:
        data = self._get_json(
            "https://geocoding-api.open-meteo.com/v1/search",
            {
                "name": city,
                "count": 1,
                "language": "zh",
                "format": "json",
            },
        )
        results = data.get("results") or []
        if not results:
            raise WeatherClientError(f"Cannot find city: {city}")

        location = results[0]
        if "latitude" not in location or "longitude" not in location:
            raise WeatherClientError(f"Unexpected geocoding response: {data}")
        return location

    def _forecast(self, latitude: float, longitude: float) -> dict[str, Any]:
        return self._get_json(
            "https://api.open-meteo.com/v1/forecast",
            {
                "latitude": latitude,
                "longitude": longitude,
                "current": (
                    "temperature_2m,relative_humidity_2m,weather_code,"
                    "wind_speed_10m,wind_direction_10m"
                ),
                "timezone": "auto",
            },
        )

    def _get_json(self, url: str, params: dict[str, Any]) -> dict[str, Any]:
        query = urllib.parse.urlencode(params)
        request = urllib.request.Request(
            f"{url}?{query}",
            headers={"User-Agent": "mini-agent-framework/0.1"},
        )
        with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
            data = json.loads(response.read().decode("utf-8"))
        if not isinstance(data, dict):
            raise WeatherClientError(f"Unexpected JSON response: {data}")
        return data


@dataclass(frozen=True)
class WeatherService:
    provider: str = "auto"
    timeout_seconds: float = 10.0

    def query(self, city: str) -> ToolResult:
        provider = self.provider.lower().strip()
        if provider == "mock":
            return MockWeatherClient().query(city)

        try:
            return OpenMeteoWeatherClient(self.timeout_seconds).query(city)
        except Exception as exc:
            if provider == "open_meteo":
                raise

            result = MockWeatherClient().query(city)
            result.data["fallback_reason"] = str(exc)
            result.content = f"{result.content}（真实天气接口暂不可用，已回退到本地演示数据。）"
            return result


def format_location_name(location: dict[str, Any]) -> str:
    parts = [
        str(location.get("name") or "").strip(),
        str(location.get("admin1") or "").strip(),
        str(location.get("country") or "").strip(),
    ]
    return "，".join(part for part in parts if part)


def format_wind(direction: object, speed: object) -> str:
    if isinstance(direction, (int, float)):
        names = ["北风", "东北风", "东风", "东南风", "南风", "西南风", "西风", "西北风"]
        name = names[int((direction + 22.5) // 45) % 8]
    else:
        name = "风向未知"

    if isinstance(speed, (int, float)):
        return f"{name} {speed} km/h"
    return name


def weather_code_to_text(code: int) -> str:
    mapping = {
        0: "晴",
        1: "大部晴朗",
        2: "局部多云",
        3: "阴",
        45: "有雾",
        48: "雾凇",
        51: "小毛毛雨",
        53: "毛毛雨",
        55: "大毛毛雨",
        56: "冻毛毛雨",
        57: "强冻毛毛雨",
        61: "小雨",
        63: "中雨",
        65: "大雨",
        66: "冻雨",
        67: "强冻雨",
        71: "小雪",
        73: "中雪",
        75: "大雪",
        77: "雪粒",
        80: "小阵雨",
        81: "阵雨",
        82: "强阵雨",
        85: "小阵雪",
        86: "强阵雪",
        95: "雷暴",
        96: "雷暴伴小冰雹",
        99: "雷暴伴强冰雹",
    }
    return mapping.get(code, f"未知天气代码 {code}")


def weather_advice(weather_code: int, temperature_c: object) -> str:
    if weather_code in {51, 53, 55, 56, 57, 61, 63, 65, 66, 67, 80, 81, 82}:
        return "出门建议带伞，雨天路滑请注意安全。"
    if weather_code in {95, 96, 99}:
        return "有雷暴风险，尽量减少户外活动。"
    if weather_code in {71, 73, 75, 77, 85, 86}:
        return "注意保暖，路面结冰或积雪时谨慎出行。"
    if isinstance(temperature_c, (int, float)) and temperature_c >= 30:
        return "气温较高，注意防晒和补水。"
    if isinstance(temperature_c, (int, float)) and temperature_c <= 5:
        return "气温较低，外出注意保暖。"
    return "天气整体平稳，按日常安排出行即可。"
